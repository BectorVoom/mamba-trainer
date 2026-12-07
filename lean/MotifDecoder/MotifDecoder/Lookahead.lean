import MotifDecoder.Mask
import MotifDecoder.Connectivity
/-!
Hybrid Motif + Ring-Closure + Dipolar Stack Machine and Formal Soundness Proof
of RDBE & Hydrogen-Interval Lookahead Pruning.

This module extends the motif stack machine with:
1. **Dipolar motifs** (`charges : List Int` per motif with local electrical neutrality
   `charges.sum = 0`, preserving `netCharge = 0` across every reachable state);
2. **Mid-generation ring closures** (`HToken.close back` in `Phase.afterBond a o`,
   bonding `src = top.1 + a` to `dst = natoms - 1 - back` with `dst ≠ src` and
   no parallel bond);
3. **RDBE & Hydrogen-Interval Lookahead Pruning** (`computeBounds`, `hInterval`,
   `rdbeTwoInterval`, `lookaheadOK`, `allowedLookahead`, `runLookahead`, `checkH`).

Main Soundness & Completeness Theorems (no `sorry`, no custom axioms, no `native_decide`):
* `computedBounds_wf`: the automatic per-element bounds `computeBounds V` extracted from
  any well-formed vocabulary `V` satisfy `BoundsWF V (computeBounds V)`.
* `completable_lookaheadOK`: any reachable state `s` that can be completed to a valid
  target molecule of formula `b` satisfies `lookaheadOK` (`b.hydrogens ∈ [hMin, hMax]`
  and `targetRdbeTwo L b ∈ [rdbeTwoMin, rdbeTwoMax]`).
* `stepLookahead_complete`: lookahead pruning never rejects the next token of any
  completable prefix.
* `acceptedLookahead_iff_acceptedBase`: lookahead-pruned generation accepts **exactly**
  the same target-molecule sequences as the unpruned grammar (zero false pruning,
  both in pure-motif mode and in hybrid motif + ring-closure mode, with neutral and
  dipolar motifs).
-/
namespace MotifDecoder

/-- Extended token alphabet adding mid-generation ring closures `close back`. -/
inductive HToken where
  | motif (m : Nat)
  | atom (a : Nat)
  | bond (o : Nat)
  | close (back : Nat)
  | end_
  deriving DecidableEq, Repr

/-- Convert a pure-motif `Token` into `HToken`. -/
def HToken.ofPure : Token → HToken
  | .motif m => .motif m
  | .atom a => .atom a
  | .bond o => .bond o
  | .end_ => .end_

/-- Optional formal-charge annotations for dipolar vocabularies (`charges[m]` gives
the formal charges of motif `m`'s atoms; defaults to 0 when neutral). -/
abbrev ChargeTable := Array (List Int)

def chargesAt (Q : ChargeTable) (V : Vocab) (m : Nat) : List Int :=
  match Q[m]? with
  | some qs => qs
  | none => List.replicate (motifAt V m).size 0

/-- Every motif's formal-charge list matches its atom count and has zero net charge
(satisfied by both neutral motifs and dipolar functional-group motifs such as
nitro `-[N+](=O)[O-]`, N-oxides `>[N+]-[O-]`, sulfoxides `>[S+]-[O-]`, azides, nitrones,
diazo, and isocyanides). -/
def DipolarVocabWF (V : Vocab) (Q : ChargeTable) : Prop :=
  ∀ m, m < V.size →
    (chargesAt Q V m).length = (motifAt V m).size ∧ (chargesAt Q V m).sum = 0

/-- Machine state for hybrid + dipolar generation, tracking open-frame membership
`inOpen : List Bool` (`true` iff the atom belongs to a frame currently on `stack`). -/
structure HState where
  elements : List Nat
  free : List Nat
  charges : List Int
  inOpen : List Bool
  bonds : List Bond
  stack : List (Nat × Nat)
  phase : Phase
  deriving Repr

def HState.init : HState :=
  { elements := [], free := [], charges := [], inOpen := [], bonds := [], stack := [],
    phase := .start }

def HState.natoms (s : HState) : Nat := s.elements.length

def HState.top (s : HState) : Nat × Nat := s.stack.headD (0, 0)

def HState.setPhase (s : HState) (p : Phase) : HState := { s with phase := p }

/-- `l[i]` for `List Bool`, `false` out of range. -/
def nthBool : List Bool → Nat → Bool
  | [], _ => false
  | x :: _, 0 => x
  | _ :: xs, i + 1 => nthBool xs i

/-- Clear `inOpen[start .. start + size)` to `false` when a frame is popped. -/
def clearRange : List Bool → Nat → Nat → List Bool
  | [], _, _ => []
  | b :: xs, 0, 0 => b :: xs
  | _ :: xs, 0, k + 1 => false :: clearRange xs 0 k
  | x :: xs, i + 1, k => x :: clearRange xs i k

/-- Sum of `free[i]` over atoms with `inOpen[i] = true`. -/
def sumOpen : List Nat → List Bool → Nat
  | [], _ => 0
  | _, [] => 0
  | f :: fs, b :: bs => (if b then f else 0) + sumOpen fs bs

def HState.openFree (s : HState) : Nat := sumOpen s.free s.inOpen

/-- Whether atoms `u` and `v` already share a bond in `bs`. -/
def hasBond (bs : List Bond) (u v : Nat) : Bool :=
  bs.any (fun b => (b.1 == u && b.2.1 == v) || (b.1 == v && b.2.1 == u))

/-- Whether `src` can form a valid ring-closure bond of order at least `minOrd`
with some existing non-adjacent atom `dst ≠ src`. -/
def canCloseFrom (s : HState) (src minOrd : Nat) : Bool :=
  decide (minOrd ≤ nth s.free src) &&
    (List.range s.natoms).any (fun dst =>
      decide (dst ≠ src) && decide (minOrd ≤ nth s.free dst) && !hasBond s.bonds src dst)

def finishedH (B : Option Budget) (s : HState) : Bool :=
  match B with
  | none => true
  | some b =>
    (s.elements ++ b.target.map Prod.fst).all (fun e => s.elements.count e == b.count e)
      && s.free.sum == b.hydrogens

/-! ### Unpruned Base Mask and Transition (Pure-Motif & Hybrid Ring-Closure) -/

def allowedBase (V : Vocab) (hybrid : Bool) (B : Option Budget) (s : HState) (t : HToken) : Bool :=
  match s.phase, t with
  | .start, .motif m => decide (m < V.size) && fits B s.elements (motifAt V m)
  | .body, .end_ => !s.stack.tail.isEmpty || finishedH B s
  | .body, .atom a => decide (a < s.top.2) && decide (1 ≤ nth s.free (s.top.1 + a))
  | .afterAtom a, .bond o =>
      decide (1 ≤ o) && decide (o ≤ 3) && decide (o ≤ nth s.free (s.top.1 + a))
  | .afterBond _ o, .motif m =>
      decide (m < V.size) && hasEntry (motifAt V m) o && fits B s.elements (motifAt V m)
  | .afterBond a o, .close back =>
      hybrid && decide (a < s.top.2) && decide (back < s.natoms) &&
      let src := s.top.1 + a
      let dst := s.natoms - 1 - back
      decide (dst ≠ src) && decide (o ≤ nth s.free src) && decide (o ≤ nth s.free dst) &&
        !hasBond s.bonds src dst
  | .afterMotif _ o m, .atom b =>
      decide (b < (motifAt V m).size) && decide (o ≤ nth (motifAt V m).free b)
  | _, _ => false

def startMotifH (V : Vocab) (Q : ChargeTable) (s : HState) (m : Nat) : HState :=
  let mt := motifAt V m
  { elements := s.elements ++ mt.elements
    free := s.free ++ mt.free
    charges := s.charges ++ chargesAt Q V m
    inOpen := s.inOpen ++ List.replicate mt.size true
    bonds := s.bonds ++ mt.bonds.map (shiftBond s.natoms)
    stack := (s.natoms, mt.size) :: s.stack
    phase := .body }

def popFrameH (s : HState) : HState :=
  let top := s.top
  { s with
    inOpen := clearRange s.inOpen top.1 top.2
    stack := s.stack.tail
    phase := if s.stack.tail.isEmpty then .done else .body }

def attachH (V : Vocab) (Q : ChargeTable) (s : HState) (a o m b : Nat) : HState :=
  let mt := motifAt V m
  let n := s.natoms
  let src := s.top.1 + a
  let dst := n + b
  { elements := s.elements ++ mt.elements
    free := subAt (subAt (s.free ++ mt.free) src o) dst o
    charges := s.charges ++ chargesAt Q V m
    inOpen := s.inOpen ++ List.replicate mt.size true
    bonds := s.bonds ++ mt.bonds.map (shiftBond n) ++ [(src, dst, o)]
    stack := (n, mt.size) :: s.stack
    phase := .body }

def closeRingH (s : HState) (a o back : Nat) : HState :=
  let src := s.top.1 + a
  let dst := s.natoms - 1 - back
  { s with
    free := subAt (subAt s.free src o) dst o
    bonds := s.bonds ++ [(src, dst, o)]
    phase := .body }

def applyH (V : Vocab) (Q : ChargeTable := #[]) (s : HState) (t : HToken) : HState :=
  match s.phase, t with
  | .start, .motif m => startMotifH V Q s m
  | .body, .end_ => popFrameH s
  | .body, .atom a => s.setPhase (.afterAtom a)
  | .afterAtom a, .bond o => s.setPhase (.afterBond a o)
  | .afterBond a o, .motif m => s.setPhase (.afterMotif a o m)
  | .afterBond a o, .close back => closeRingH s a o back
  | .afterMotif a o m, .atom b => attachH V Q s a o m b
  | _, _ => s

def stepBase (V : Vocab) (Q : ChargeTable) (hybrid : Bool) (B : Option Budget)
    (s : HState) (t : HToken) : Option HState :=
  if allowedBase V hybrid B s t then some (applyH V Q s t) else none

def runBase (V : Vocab) (Q : ChargeTable) (hybrid : Bool) (B : Option Budget) :
    HState → List HToken → Option HState
  | s, [] => some s
  | s, t :: ts =>
    match stepBase V Q hybrid B s t with
    | some s' => runBase V Q hybrid B s' ts
    | none => none

def AcceptedBase (V : Vocab) (Q : ChargeTable) (hybrid : Bool) (B : Option Budget)
    (ts : List HToken) (s : HState) : Prop :=
  runBase V Q hybrid B HState.init ts = some s ∧ s.phase = .done

/-! ### Vocabulary Bounds and RDBE & Hydrogen-Interval Lookahead Rules -/

/-- Element-wise lookahead parameters extracted from `V`. -/
structure LookaheadBounds where
  alphabet : List Nat
  u : Nat → Int
  lTree : Nat → Int
  parity : Option (Nat → Nat)
  stdExcess : Nat → Int

def elemPresent (V : Vocab) (e : Nat) : Bool :=
  (List.range V.size).any (fun m => (motifAt V m).elements.contains e)

def motifSumInt (mt : Motif) (w : Nat → Int) : Int :=
  (mt.elements.map w).sum

def motifSumNat (mt : Motif) (w : Nat → Nat) : Nat :=
  (mt.elements.map w).sum

/-- Soundness condition on `LookaheadBounds` with respect to `V`:
1. `nodup`: `alphabet` has no duplicate atomic numbers;
2. `elems_in`: every element of every motif in `V` lies in `alphabet`;
3. `ub`: `(F_m : Int) - 2 ≤ motifSumInt m u` for every motif `m`;
4. `lb0`: `motifSumInt m lTree ≤ (F_m : Int)` (root / unattached lower bound);
5. `lb`: for any attachable bond order `1 ≤ o ≤ 3` (`hasEntry m o = true`),
   `motifSumInt m lTree ≤ (F_m : Int) - 2 * o`;
6. `par`: if `parity = some p`, every motif `m` preserves valence parity mod 2. -/
structure BoundsWF (V : Vocab) (L : LookaheadBounds) : Prop where
  nodup : L.alphabet.Nodup
  elems_in : ∀ m, m < V.size → ∀ e ∈ (motifAt V m).elements, e ∈ L.alphabet
  ub : ∀ m, m < V.size →
    ((motifAt V m).free.sum : Int) - 2 ≤ motifSumInt (motifAt V m) L.u
  lb0 : ∀ m, m < V.size →
    motifSumInt (motifAt V m) L.lTree ≤ ((motifAt V m).free.sum : Int)
  lb : ∀ m, m < V.size → ∀ o, 1 ≤ o → o ≤ 3 → hasEntry (motifAt V m) o = true →
    motifSumInt (motifAt V m) L.lTree ≤ ((motifAt V m).free.sum : Int) - 2 * (o : Int)
  par : ∀ p, L.parity = some p → ∀ m, m < V.size →
    (motifAt V m).free.sum % 2 = motifSumNat (motifAt V m) p % 2

/-! #### Automatic Vocabulary Bound Extraction (`computeBounds`) -/

def stdHeavyElements : List Nat := [6, 7, 8, 9, 15, 16, 17, 35, 53]

def stdValenceExcess : Nat → Int
  | 6 => 2 | 7 => 1 | 8 => 0 | 9 => -1 | 15 => 1
  | 16 => 0 | 17 => -1 | 35 => -1 | 53 => -1
  | _ => 0

def initLTree : Nat → Int
  | 6 => -2 | 7 => -3 | 8 => -2 | 9 => -1 | 15 => -3
  | 16 => -2 | 17 => -1 | 35 => -1 | 53 => -1
  | _ => -3

def stdParity : Nat → Nat
  | 6 => 0 | 1 => 1 | 7 => 1 | 8 => 0 | 9 => 1
  | 15 => 1 | 16 => 0 | 17 => 1 | 35 => 1 | 53 => 1
  | _ => 0

def insertUnique (acc : List Nat) (x : Nat) : List Nat :=
  if x ∈ acc then acc else acc ++ [x]

def dedupNats (xs : List Nat) : List Nat :=
  xs.foldl insertUnique []

def degOrder (mt : Motif) (idx : Nat) : Nat :=
  (mt.bonds.map (fun b =>
    (if b.1 == idx then b.2.2 else 0) + (if b.2.1 == idx then b.2.2 else 0))).sum

/-- Eagerly tabulated `Nat → Int` function (64-entry array for `z < 64`, avoiding closure PAP chains). -/
structure IntFn where
  tbl : Array Int
  rest : Nat → Int

def IntFn.eval (t : IntFn) (z : Nat) : Int :=
  if h : z < t.tbl.size then t.tbl[z] else t.rest z

def IntFn.ofFn (f : Nat → Int) : IntFn :=
  { tbl := Array.ofFn (fun (i : Fin 64) => f i.val), rest := f }

@[simp] theorem IntFn.eval_ofFn (f : Nat → Int) : (IntFn.ofFn f).eval = f := by
  funext z
  unfold IntFn.eval IntFn.ofFn
  dsimp only []
  split
  · simp
  · rfl

private theorem foldl_intFn_eval (ms : List Nat) (step : Nat → (Nat → Int) → (Nat → Int))
    (f0 : Nat → Int) :
    (ms.foldl (fun (acc : IntFn) m => IntFn.ofFn (step m acc.eval)) (IntFn.ofFn f0)).eval =
      ms.foldl (fun acc m => step m acc) f0 := by
  induction ms generalizing f0 with
  | nil => simp
  | cons m ms ih => simp [ih]

def updateMotifU (mt : Motif) (u : Nat → Int) : Nat → Int :=
  let phi : Int := (mt.free.sum : Int) - 2
  if decide (motifSumInt mt u < phi) then
    let u1Box := (List.range mt.size).foldl (fun (uCur : IntFn) idx =>
      let e := nth mt.elements idx
      let valExcess : Int := ((nth mt.free idx + degOrder mt idx : Nat) : Int) - 2
      IntFn.ofFn (fun z =>
        let cur := uCur.eval z
        if decide (z = e ∧ cur < valExcess) then valExcess else cur)) (IntFn.ofFn u)
    let u1 := u1Box.eval
    if decide (motifSumInt mt u1 < phi) then
      match mt.elements with
      | [] => u1
      | e0 :: _ =>
        let diff := phi - motifSumInt mt u1
        fun z => if decide (z = e0) then u1 z + diff else u1 z
    else u1
  else u

def maxFree (mt : Motif) : Nat :=
  mt.free.foldl max 0

def motifPsi (mt : Motif) : Int :=
  (mt.free.sum : Int) - 2 * ((min (maxFree mt) 3 : Nat) : Int)

def updateMotifLTree (mt : Motif) (l : Nat → Int) : Nat → Int :=
  if decide (motifPsi mt < motifSumInt mt l) then
    fun z => if decide (z ∈ mt.elements) then min (l z) (-3) else l z
  else l

/-- Compute tight sound `LookaheadBounds` directly from `V`, matching
`MotifVocab::from_parts_with_charges` in Rust on all connected vocabularies. -/
def computeBounds (V : Vocab) : LookaheadBounds :=
  let motifIds := List.range V.size
  let alphabet := dedupNats (stdHeavyElements ++ motifIds.flatMap (fun m => (motifAt V m).elements))
  let uBox := motifIds.foldl
    (fun (acc : IntFn) m => IntFn.ofFn (updateMotifU (motifAt V m) acc.eval))
    (IntFn.ofFn stdValenceExcess)
  let lBox := motifIds.foldl
    (fun (acc : IntFn) m => IntFn.ofFn (updateMotifLTree (motifAt V m) acc.eval))
    (IntFn.ofFn initLTree)
  let parityOKAll := motifIds.all (fun m =>
    (motifAt V m).free.sum % 2 == motifSumNat (motifAt V m) stdParity % 2)
  { alphabet := alphabet
    u := uBox.eval
    lTree := lBox.eval
    parity := if parityOKAll then some stdParity else none
    stdExcess := stdValenceExcess }

private theorem nodup_foldl_insertUnique :
    ∀ (xs acc : List Nat), acc.Nodup → (xs.foldl insertUnique acc).Nodup
  | [], acc, h => h
  | x :: xs, acc, h => by
    simp only [List.foldl_cons, insertUnique]
    by_cases hx : x ∈ acc
    · simp only [hx, ↓reduceIte]
      exact nodup_foldl_insertUnique xs acc h
    · simp only [hx, ↓reduceIte]
      have h' : (acc ++ [x]).Nodup := by
        rw [List.nodup_append]
        refine ⟨h, List.Pairwise.cons (fun _ hmem => by cases hmem) List.Pairwise.nil, ?_⟩
        intro a ha b hb hab
        simp only [List.mem_singleton] at hb
        subst hb; subst hab
        exact hx ha
      exact nodup_foldl_insertUnique xs (acc ++ [x]) h'

private theorem mem_foldl_insertUnique_of_acc :
    ∀ (xs acc : List Nat) {z : Nat}, z ∈ acc → z ∈ xs.foldl insertUnique acc
  | [], _, _, hz => hz
  | x :: xs, acc, _, hz => by
    simp only [List.foldl_cons, insertUnique]
    by_cases hx : x ∈ acc
    · simp only [hx, ↓reduceIte]
      exact mem_foldl_insertUnique_of_acc xs acc hz
    · simp only [hx, ↓reduceIte]
      exact mem_foldl_insertUnique_of_acc xs (acc ++ [x]) (List.mem_append_left _ hz)

private theorem mem_foldl_insertUnique :
    ∀ (xs acc : List Nat) {z : Nat}, z ∈ xs → z ∈ xs.foldl insertUnique acc
  | [], _, _, hz => by cases hz
  | x :: xs, acc, z, hz => by
    simp only [List.foldl_cons, insertUnique]
    simp only [List.mem_cons] at hz
    rcases hz with rfl | hz
    · by_cases hx : z ∈ acc
      · simp only [hx, ↓reduceIte]
        exact mem_foldl_insertUnique_of_acc xs acc hx
      · simp only [hx, ↓reduceIte]
        exact mem_foldl_insertUnique_of_acc xs (acc ++ [z]) (by simp)
    · by_cases hx : x ∈ acc
      · simp only [hx, ↓reduceIte]; exact mem_foldl_insertUnique xs acc hz
      · simp only [hx, ↓reduceIte]; exact mem_foldl_insertUnique xs (acc ++ [x]) hz

private theorem map_sum_mono {els : List Nat} {f g : Nat → Int} (h : ∀ z, f z ≤ g z) :
    (els.map f).sum ≤ (els.map g).sum := by
  induction els with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    have hx := h x
    omega

private theorem updateMotifU_mono (mt : Motif) (u : Nat → Int) (z : Nat) :
    u z ≤ updateMotifU mt u z := by
  unfold updateMotifU
  by_cases h1 : motifSumInt mt u < (mt.free.sum : Int) - 2
  · simp only [decide_eq_true h1, ↓reduceIte]
    have hu1_eq : ((List.range mt.size).foldl (fun (uCur : IntFn) idx =>
        let e := nth mt.elements idx
        let valExcess : Int := ((nth mt.free idx + degOrder mt idx : Nat) : Int) - 2
        IntFn.ofFn (fun z =>
          let cur := uCur.eval z
          if decide (z = e ∧ cur < valExcess) then valExcess else cur)) (IntFn.ofFn u)).eval =
      (List.range mt.size).foldl (fun uCur idx =>
        let e := nth mt.elements idx
        let valExcess : Int := ((nth mt.free idx + degOrder mt idx : Nat) : Int) - 2
        fun w => if decide (w = e ∧ uCur w < valExcess) then valExcess else uCur w) u :=
      foldl_intFn_eval (List.range mt.size)
        (fun idx uCur =>
          let e := nth mt.elements idx
          let valExcess : Int := ((nth mt.free idx + degOrder mt idx : Nat) : Int) - 2
          fun w => if decide (w = e ∧ uCur w < valExcess) then valExcess else uCur w) u
    rw [hu1_eq]
    have hfold : ∀ (idxs : List Nat) (u0 : Nat → Int),
        u0 z ≤ (idxs.foldl (fun uCur idx =>
          let e := nth mt.elements idx
          let valExcess : Int := ((nth mt.free idx + degOrder mt idx : Nat) : Int) - 2
          fun w => if decide (w = e ∧ uCur w < valExcess) then valExcess else uCur w) u0) z := by
      intro idxs
      induction idxs with
      | nil => intro u0; exact Int.le_refl _
      | cons i is ih =>
        intro u0
        simp only [List.foldl_cons]
        have hstep : u0 z ≤ (if decide (z = nth mt.elements i ∧
            u0 z < ((nth mt.free i + degOrder mt i : Nat) : Int) - 2)
            then ((nth mt.free i + degOrder mt i : Nat) : Int) - 2 else u0 z) := by
          split
          · next hc => have hc' := of_decide_eq_true hc; omega
          · exact Int.le_refl _
        exact Int.le_trans hstep (ih _)
    let u1 := (List.range mt.size).foldl (fun uCur idx =>
      let e := nth mt.elements idx
      let valExcess : Int := ((nth mt.free idx + degOrder mt idx : Nat) : Int) - 2
      fun w => if decide (w = e ∧ uCur w < valExcess) then valExcess else uCur w) u
    have hu1 : u z ≤ u1 z := hfold (List.range mt.size) u
    change u z ≤ (if decide (motifSumInt mt u1 < (mt.free.sum : Int) - 2) then
      match mt.elements with
      | [] => u1
      | e0 :: _ => fun w => if decide (w = e0) then u1 w + ((mt.free.sum : Int) - 2 - motifSumInt mt u1) else u1 w
      else u1) z
    by_cases h2 : motifSumInt mt u1 < (mt.free.sum : Int) - 2
    · simp only [decide_eq_true h2, ↓reduceIte]
      cases mt.elements with
      | nil => exact hu1
      | cons e0 rest =>
        simp only []
        split <;> omega
    · simp only [decide_eq_false h2, Bool.false_eq_true, ↓reduceIte]
      exact hu1
  · simp only [decide_eq_false h1, Bool.false_eq_true, ↓reduceIte]
    exact Int.le_refl _

private theorem updateMotifU_spec {mt : Motif} (hpos : 0 < mt.size) (u : Nat → Int) :
    (mt.free.sum : Int) - 2 ≤ motifSumInt mt (updateMotifU mt u) := by
  unfold updateMotifU
  by_cases h1 : motifSumInt mt u < (mt.free.sum : Int) - 2
  · simp only [decide_eq_true h1, ↓reduceIte]
    let u1 := ((List.range mt.size).foldl (fun (uCur : IntFn) idx =>
      let e := nth mt.elements idx
      let valExcess : Int := ((nth mt.free idx + degOrder mt idx : Nat) : Int) - 2
      IntFn.ofFn (fun z =>
        let cur := uCur.eval z
        if decide (z = e ∧ cur < valExcess) then valExcess else cur)) (IntFn.ofFn u)).eval
    change (mt.free.sum : Int) - 2 ≤ motifSumInt mt
      (if decide (motifSumInt mt u1 < (mt.free.sum : Int) - 2) then
        match mt.elements with
        | [] => u1
        | e0 :: _ => fun w => if decide (w = e0) then u1 w + ((mt.free.sum : Int) - 2 - motifSumInt mt u1) else u1 w
       else u1)
    by_cases h2 : motifSumInt mt u1 < (mt.free.sum : Int) - 2
    · simp only [decide_eq_true h2, ↓reduceIte]
      cases hmels : mt.elements with
      | nil => unfold Motif.size at hpos; simp [hmels] at hpos
      | cons e0 rest =>
        let diff := (mt.free.sum : Int) - 2 - motifSumInt mt u1
        let u2 : Nat → Int := fun w => if decide (w = e0) then u1 w + diff else u1 w
        have hdiff : 0 < diff := by dsimp [diff]; omega
        have hmono : ∀ z, u1 z ≤ u2 z := by
          intro z; dsimp [u2]; split <;> omega
        have hrest : (rest.map u1).sum ≤ (rest.map u2).sum := map_sum_mono hmono
        have he0 : u2 e0 = u1 e0 + diff := by dsimp [u2]; simp
        have hsum1 : motifSumInt mt u1 = u1 e0 + (rest.map u1).sum := by
          unfold motifSumInt; simp [hmels]
        have hsum2 : motifSumInt mt u2 = u2 e0 + (rest.map u2).sum := by
          unfold motifSumInt; simp [hmels]
        change (mt.free.sum : Int) - 2 ≤ motifSumInt mt u2
        rw [hsum2]
        dsimp only [diff] at he0
        omega
    · simp only [decide_eq_false h2, Bool.false_eq_true, ↓reduceIte]
      omega
  · simp only [decide_eq_false h1, Bool.false_eq_true, ↓reduceIte]
    omega

private theorem foldl_max_ge_acc (xs : List Nat) (acc : Nat) :
    acc ≤ xs.foldl max acc := by
  induction xs generalizing acc with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left acc x) (ih (max acc x))

private theorem foldl_max_le_sum (xs : List Nat) (acc : Nat) :
    xs.foldl max acc ≤ acc + xs.sum := by
  induction xs generalizing acc with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.sum_cons]
    have h := ih (max acc x)
    have hm : max acc x ≤ acc + x := by rw [Nat.max_def]; split <;> omega
    omega

private theorem nth_le_foldl_max (xs : List Nat) (i acc : Nat) :
    nth xs i ≤ xs.foldl max acc := by
  induction xs generalizing i acc with
  | nil => simp [nth]
  | cons x xs ih =>
    cases i with
    | zero =>
      simp only [nth, List.foldl_cons]
      exact Nat.le_trans (Nat.le_max_right acc x) (foldl_max_ge_acc xs (max acc x))
    | succ j =>
      simp only [nth, List.foldl_cons]
      exact ih j (max acc x)

private theorem sum_map_le_zero {els : List Nat} {l : Nat → Int} (h : ∀ z ∈ els, l z ≤ 0) :
    (els.map l).sum ≤ 0 := by
  induction els with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    have hx := h x (List.mem_cons_self ..)
    have hxs := ih (fun z hz => h z (List.mem_cons_of_mem _ hz))
    omega

private theorem updateMotifLTree_mono (mt : Motif) (l : Nat → Int) (z : Nat) :
    updateMotifLTree mt l z ≤ l z := by
  unfold updateMotifLTree
  split
  · dsimp only []
    split
    · exact Int.min_le_left _ _
    · exact Int.le_refl _
  · exact Int.le_refl _

private theorem updateMotifLTree_nonpos (mt : Motif) {l : Nat → Int}
    (hl : ∀ z, l z ≤ 0) (z : Nat) :
    updateMotifLTree mt l z ≤ 0 :=
  Int.le_trans (updateMotifLTree_mono mt l z) (hl z)

private theorem updateMotifLTree_spec {mt : Motif} (hwf : mt.WF) (l : Nat → Int) :
    motifSumInt mt (updateMotifLTree mt l) ≤ motifPsi mt := by
  unfold updateMotifLTree
  by_cases h1 : motifPsi mt < motifSumInt mt l
  · simp only [decide_eq_true h1, ↓reduceIte]
    let l' : Nat → Int := fun z => if decide (z ∈ mt.elements) then min (l z) (-3) else l z
    have hmem_le : ∀ z ∈ mt.elements, l' z ≤ -3 := by
      intro z hz
      dsimp [l']
      simp only [decide_eq_true hz, ↓reduceIte]
      exact Int.min_le_right _ _
    have hsum_le : motifSumInt mt l' ≤ -3 := by
      have hpos := hwf.pos
      cases hmels : mt.elements with
      | nil => unfold Motif.size at hpos; simp [hmels] at hpos
      | cons e0 rest =>
        have he0 : l' e0 ≤ -3 := hmem_le e0 (by simp [hmels])
        have hrest : (rest.map l').sum ≤ 0 :=
          sum_map_le_zero (fun z hz => Int.le_trans (hmem_le z (by simp [hmels, hz])) (by omega))
        unfold motifSumInt
        simp only [hmels, List.map_cons, List.sum_cons]
        change l' e0 + (rest.map l').sum ≤ -3
        omega
    have hmax_le : maxFree mt ≤ mt.free.sum := by
      simpa [maxFree] using foldl_max_le_sum mt.free 0
    have hpsi_ge : -3 ≤ motifPsi mt := by
      unfold motifPsi
      rw [Nat.min_def]
      split <;> omega
    exact Int.le_trans hsum_le hpsi_ge
  · simp only [decide_eq_false h1, Bool.false_eq_true, ↓reduceIte]
    omega

/-- **Headline Theorem 0 (`computedBounds_wf`)**:
For any well-formed vocabulary `V`, `computeBounds V` satisfies `BoundsWF V (computeBounds V)`. -/
theorem computedBounds_wf {V : Vocab} (hV : VocabWF V) :
    BoundsWF V (computeBounds V) := by
  refine
    { nodup := nodup_foldl_insertUnique _ [] List.nodup_nil
      elems_in := ?_
      ub := ?_
      lb0 := ?_
      lb := ?_
      par := ?_ }
  · intro m hm e he
    simp only [computeBounds, dedupNats]
    apply mem_foldl_insertUnique
    apply List.mem_append_right
    rw [List.mem_flatMap]
    exact ⟨m, List.mem_range.2 hm, he⟩
  · intro m hm
    have hub_fold : ∀ (ms : List Nat) (u0 : Nat → Int),
        (∀ k ∈ ms, k < V.size) →
        (∀ z, u0 z ≤ (ms.foldl (fun acc k => updateMotifU (motifAt V k) acc) u0) z) ∧
        (∀ k ∈ ms, ((motifAt V k).free.sum : Int) - 2 ≤
          motifSumInt (motifAt V k) (ms.foldl (fun acc j => updateMotifU (motifAt V j) acc) u0)) := by
      intro ms
      induction ms with
      | nil =>
        intro u0 _
        exact ⟨fun _ => Int.le_refl _, fun _ hk => by cases hk⟩
      | cons k ks ih =>
        intro u0 hms
        have hk : k < V.size := hms k (List.mem_cons_self ..)
        have hks : ∀ j ∈ ks, j < V.size := fun j hj => hms j (List.mem_cons_of_mem _ hj)
        let u1 := updateMotifU (motifAt V k) u0
        obtain ⟨hmono_ks, hspec_ks⟩ := ih u1 hks
        simp only [List.foldl_cons]
        refine ⟨fun z => Int.le_trans (updateMotifU_mono _ u0 z) (hmono_ks z), ?_⟩
        intro j hj
        simp only [List.mem_cons] at hj
        rcases hj with rfl | hj
        · exact Int.le_trans (updateMotifU_spec (hV j hk).pos u0) (map_sum_mono hmono_ks)
        · exact hspec_ks j hj
    simp only [computeBounds]
    rw [foldl_intFn_eval (List.range V.size) (fun k acc => updateMotifU (motifAt V k) acc) stdValenceExcess]
    exact (hub_fold (List.range V.size) stdValenceExcess (fun k hk => List.mem_range.1 hk)).2
      m (List.mem_range.2 hm)
  · intro m hm
    have hinit_le : ∀ z, initLTree z ≤ 0 := by
      intro z; unfold initLTree; repeat (first | split | omega)
    have hnonpos_fold : ∀ (ms : List Nat) (l0 : Nat → Int),
        (∀ z, l0 z ≤ 0) →
        ∀ z, (ms.foldl (fun acc k => updateMotifLTree (motifAt V k) acc) l0) z ≤ 0 := by
      intro ms
      induction ms with
      | nil => intro l0 hl0; exact hl0
      | cons k ks ih =>
        intro l0 hl0
        simp only [List.foldl_cons]
        exact ih _ (updateMotifLTree_nonpos (motifAt V k) hl0)
    have hle0 := sum_map_le_zero (els := (motifAt V m).elements) (fun z _ =>
      hnonpos_fold (List.range V.size) initLTree hinit_le z)
    simp only [computeBounds, motifSumInt]
    rw [foldl_intFn_eval (List.range V.size) (fun k acc => updateMotifLTree (motifAt V k) acc) initLTree]
    omega
  · intro m hm o ho1 ho3 hentry
    have hlb_fold : ∀ (ms : List Nat) (l0 : Nat → Int),
        (∀ k ∈ ms, k < V.size) →
        (∀ z, (ms.foldl (fun acc k => updateMotifLTree (motifAt V k) acc) l0) z ≤ l0 z) ∧
        (∀ k ∈ ms, motifSumInt (motifAt V k)
          (ms.foldl (fun acc j => updateMotifLTree (motifAt V j) acc) l0) ≤ motifPsi (motifAt V k)) := by
      intro ms
      induction ms with
      | nil =>
        intro l0 _
        exact ⟨fun _ => Int.le_refl _, fun _ hk => by cases hk⟩
      | cons k ks ih =>
        intro l0 hms
        have hk : k < V.size := hms k (List.mem_cons_self ..)
        have hks : ∀ j ∈ ks, j < V.size := fun j hj => hms j (List.mem_cons_of_mem _ hj)
        let l1 := updateMotifLTree (motifAt V k) l0
        obtain ⟨hmono_ks, hspec_ks⟩ := ih l1 hks
        simp only [List.foldl_cons]
        refine ⟨fun z => Int.le_trans (hmono_ks z) (updateMotifLTree_mono _ l0 z), ?_⟩
        intro j hj
        simp only [List.mem_cons] at hj
        rcases hj with rfl | hj
        · exact Int.le_trans (map_sum_mono hmono_ks) (updateMotifLTree_spec (hV j hk) l0)
        · exact hspec_ks j hj
    have hpsi := (hlb_fold (List.range V.size) initLTree (fun k hk => List.mem_range.1 hk)).2
      m (List.mem_range.2 hm)
    obtain ⟨b0, _, hfb0⟩ := (hasEntry_iff _ _).1 hentry
    have ho_le_max : o ≤ maxFree (motifAt V m) :=
      Nat.le_trans hfb0 (nth_le_foldl_max (motifAt V m).free b0 0)
    have ho_le_min : o ≤ min (maxFree (motifAt V m)) 3 := by
      rw [Nat.min_def]; split <;> omega
    simp only [computeBounds]
    rw [foldl_intFn_eval (List.range V.size) (fun k acc => updateMotifLTree (motifAt V k) acc) initLTree]
    unfold motifPsi at hpsi
    omega
  · intro p hp m hm
    simp only [computeBounds] at hp
    split at hp
    · next hall =>
      injection hp with hp_eq
      subst hp_eq
      rw [List.all_eq_true] at hall
      have hm_eq := hall m (List.mem_range.2 hm)
      simpa [beq_iff_eq] using hm_eq
    · simp at hp

/-! ### Lookahead Interval Definitions -/

def budgetWithin (V : Vocab) (L : LookaheadBounds) (b : Budget) (els : List Nat) : Bool :=
  (els ++ b.target.map Prod.fst).all (fun e =>
    decide (els.count e ≤ b.count e) &&
    (decide (b.count e - els.count e == 0) || (decide (e ∈ L.alphabet) && elemPresent V e)))

def remCount (b : Budget) (els : List Nat) (e : Nat) : Nat :=
  b.count e - els.count e

def remAtoms (L : LookaheadBounds) (b : Budget) (els : List Nat) : Nat :=
  (L.alphabet.map (fun e => remCount b els e)).sum

def remWeightedInt (L : LookaheadBounds) (b : Budget) (els : List Nat) (w : Nat → Int) : Int :=
  (L.alphabet.map (fun e => w e * (remCount b els e : Int))).sum

def remWeightedNat (L : LookaheadBounds) (b : Budget) (els : List Nat) (w : Nat → Nat) : Nat :=
  (L.alphabet.map (fun e => w e * remCount b els e)).sum

def parityOK (L : LookaheadBounds) (b : Budget) (s : HState) : Bool :=
  match L.parity with
  | none => true
  | some p =>
    let curF := if s.phase == .start then 0 else s.free.sum
    (curF + remWeightedNat L b s.elements p) % 2 == b.hydrogens % 2

def maxInt (x y : Int) : Int := if x ≤ y then y else x

def bodyInterval (hybrid : Bool) (rem : Nat) (fCur fOpen fFrozen uRem lRem : Int) :
    Option (Int × Int) :=
  if decide (0 < rem) && decide (fOpen ≤ 0) then none
  else if decide (rem = 0) && decide (fOpen = 0) then
    if decide (0 ≤ fCur) then some (fCur, fCur) else none
  else
    let hMax := fCur + uRem
    let hMin :=
      if hybrid then
        maxInt 0 (fFrozen - fOpen - uRem)
      else
        let stackLb := fFrozen + maxInt 0 (fOpen - 3 * (rem : Int))
        maxInt 0 (maxInt (fCur + lRem) stackLb)
    if decide (0 ≤ hMax) && decide (hMin ≤ hMax) then some (hMin, hMax) else none

def rawPhaseInterval (V : Vocab) (L : LookaheadBounds) (hybrid : Bool) (b : Budget) (s : HState) :
    Option (Int × Int) :=
  let rem := remAtoms L b s.elements
  let uRem := remWeightedInt L b s.elements L.u
  let lRem := remWeightedInt L b s.elements L.lTree
  let fCur : Int := s.free.sum
  let fOpen : Int := s.openFree
  let fFrozen : Int := fCur - fOpen
  match s.phase with
  | .start =>
    if decide (rem = 0) then none
    else
      let hMax := 2 + uRem
      let hMin := if hybrid then 0 else maxInt 0 lRem
      if decide (0 ≤ hMax) && decide (hMin ≤ hMax) then some (hMin, hMax) else none
  | .body => bodyInterval hybrid rem fCur fOpen fFrozen uRem lRem
  | .afterAtom a =>
    if s.stack.isEmpty || !decide (a < s.top.2) then none
    else
      let src := s.top.1 + a
      let canAttach := decide (0 < rem)
      let canClose := hybrid && canCloseFrom s src 1
      if !canAttach && !canClose then none
      else
        let hMax := if canAttach then fCur + uRem else fCur - 2 + uRem
        let hMin :=
          if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
          else
            let stackLb := fFrozen + maxInt 0 (fOpen - 3 * (rem : Int))
            maxInt 0 (maxInt (fCur + lRem) stackLb)
        if decide (0 ≤ hMax) && decide (hMin ≤ hMax) then some (hMin, hMax) else none
  | .afterBond a o =>
    if s.stack.isEmpty || !decide (a < s.top.2) then none
    else
      let src := s.top.1 + a
      let oI : Int := o
      let canAttach := decide (0 < rem)
      let canClose := hybrid && canCloseFrom s src o
      if !canAttach && !canClose then none
      else
        let hMax := if canAttach then fCur - 2 * (oI - 1) + uRem else fCur - 2 * oI + uRem
        let hMin :=
          if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
          else
            let stackLb := fFrozen + maxInt 0 (fOpen - oI - 3 * ((rem - 1 : Nat) : Int))
            maxInt 0 (maxInt (fCur + lRem) stackLb)
        if decide (0 ≤ hMax) && decide (hMin ≤ hMax) then some (hMin, hMax) else none
  | .afterMotif _ o m =>
    if !decide (m < V.size) || !fits (some b) s.elements (motifAt V m) then none
    else
      let mt := motifAt V m
      let remAfter := rem - mt.size
      let deltaF : Int := (mt.free.sum : Int) - 2 * (o : Int)
      bodyInterval hybrid remAfter (fCur + deltaF) (fOpen + deltaF) fFrozen
        (uRem - motifSumInt mt L.u) (lRem - motifSumInt mt L.lTree)
  | .done =>
    if decide (rem = 0) then some (fCur, fCur) else none

/-- Raw signed interval before `toNat` conversion (always satisfies `0 ≤ lo ≤ hi` when `some`). -/
def rawHInterval (V : Vocab) (L : LookaheadBounds) (hybrid : Bool) (b : Budget) (s : HState) :
    Option (Int × Int) :=
  if !budgetWithin V L b s.elements || !parityOK L b s then none
  else
    match rawPhaseInterval V L hybrid b s with
    | some (lo, hi) =>
      if decide (0 ≤ lo) && decide (lo ≤ hi) then some (lo, hi) else none
    | none => none

/-- Achievable final hydrogen-count interval `(hMin, hMax)` from state `s`. -/
def hInterval (V : Vocab) (L : LookaheadBounds) (hybrid : Bool) (b : Budget) (s : HState) :
    Option (Nat × Nat) :=
  match rawHInterval V L hybrid b s with
  | some (lo, hi) => some (lo.toNat, hi.toNat)
  | none => none

/-- Standard-reference `2 * RDBE` of a target formula `b`. -/
def targetRdbeTwo (L : LookaheadBounds) (b : Budget) : Int :=
  2 + (L.alphabet.map (fun e => L.stdExcess e * (b.count e : Int))).sum - (b.hydrogens : Int)

/-- Achievable `2 * RDBE` interval `(rdbeTwoMin, rdbeTwoMax)`. -/
def rdbeTwoInterval (V : Vocab) (L : LookaheadBounds) (hybrid : Bool) (b : Budget) (s : HState) :
    Option (Int × Int) :=
  match hInterval V L hybrid b s with
  | none => none
  | some (hMin, hMax) =>
    let sStd := 2 + (L.alphabet.map (fun e => L.stdExcess e * (b.count e : Int))).sum
    some (sStd - (hMax : Int), sStd - (hMin : Int))

/-- Whether `b` is achievable according to the RDBE & hydrogen-interval lookahead test. -/
def lookaheadOK (V : Vocab) (L : LookaheadBounds) (hybrid : Bool) (b : Budget) (s : HState) : Bool :=
  match hInterval V L hybrid b s with
  | none => false
  | some (lo, hi) => decide (lo ≤ b.hydrogens) && decide (b.hydrogens ≤ hi)

/-- Equivalence between the hydrogen-interval check and the `2 * RDBE` interval check. -/
theorem rdbeTwoInterval_iff_lookaheadOK (V : Vocab) (L : LookaheadBounds) (hybrid : Bool)
    (b : Budget) (s : HState) :
    (match rdbeTwoInterval V L hybrid b s with
      | none => false
      | some (rMin, rMax) => decide (rMin ≤ targetRdbeTwo L b) && decide (targetRdbeTwo L b ≤ rMax))
      = lookaheadOK V L hybrid b s := by
  unfold rdbeTwoInterval lookaheadOK targetRdbeTwo
  cases hInterval V L hybrid b s with
  | none => rfl
  | some p =>
    obtain ⟨hMin, hMax⟩ := p
    dsimp only []
    cases hb1 : decide (hMin ≤ b.hydrogens) <;> cases hb2 : decide (b.hydrogens ≤ hMax)
    · have h1 := of_decide_eq_false hb1
      cases hd1 : decide (2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMax ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens) <;>
      cases hd2 : decide (2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMin) <;>
        simp_all <;> omega
    · have h1 := of_decide_eq_false hb1
      cases hd1 : decide (2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMax ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens) <;>
      cases hd2 : decide (2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMin) <;>
        simp_all <;> omega
    · have h2 := of_decide_eq_false hb2
      cases hd1 : decide (2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMax ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens) <;>
      cases hd2 : decide (2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMin) <;>
        simp_all <;> omega
    · have h1 := of_decide_eq_true hb1
      have h2 := of_decide_eq_true hb2
      have ha : 2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMax ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens := by omega
      have hb : 2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑b.hydrogens ≤
          2 + (List.map (fun e => L.stdExcess e * ↑(b.count e)) L.alphabet).sum - ↑hMin := by omega
      rw [decide_eq_true ha, decide_eq_true hb]

/-- Lookahead-pruned transition mask: allows `t` iff `s` passes lookahead, `allowedBase`
accepts `t`, and the successor state `applyH V Q s t` also passes lookahead. -/
def allowedLookahead (V : Vocab) (Q : ChargeTable) (L : LookaheadBounds) (hybrid : Bool)
    (B : Option Budget) (s : HState) (t : HToken) : Bool :=
  match B with
  | none => allowedBase V hybrid none s t
  | some b =>
    lookaheadOK V L hybrid b s &&
      allowedBase V hybrid (some b) s t &&
      lookaheadOK V L hybrid b (applyH V Q s t)

def stepLookahead (V : Vocab) (Q : ChargeTable) (L : LookaheadBounds) (hybrid : Bool)
    (B : Option Budget) (s : HState) (t : HToken) : Option HState :=
  if allowedLookahead V Q L hybrid B s t then some (applyH V Q s t) else none

def runLookahead (V : Vocab) (Q : ChargeTable) (L : LookaheadBounds) (hybrid : Bool)
    (B : Option Budget) : HState → List HToken → Option HState
  | s, [] => some s
  | s, t :: ts =>
    match stepLookahead V Q L hybrid B s t with
    | some s' => runLookahead V Q L hybrid B s' ts
    | none => none

def AcceptedLookahead (V : Vocab) (Q : ChargeTable) (L : LookaheadBounds) (hybrid : Bool)
    (B : Option Budget) (ts : List HToken) (s : HState) : Prop :=
  runLookahead V Q L hybrid B HState.init ts = some s ∧ s.phase = .done

def checkFromH (V : Vocab) (Q : ChargeTable) (L : LookaheadBounds) (hybrid lookahead : Bool)
    (B : Option Budget) : HState → Nat → List HToken → Except Nat HState
  | s, i, [] => if s.phase = .done then .ok s else .error i
  | s, i, t :: ts =>
    let ok := if lookahead then allowedLookahead V Q L hybrid B s t else allowedBase V hybrid B s t
    if ok then checkFromH V Q L hybrid lookahead B (applyH V Q s t) (i + 1) ts else .error i

def checkH (V : Vocab) (Q : ChargeTable) (L : LookaheadBounds) (hybrid lookahead : Bool)
    (B : Option Budget) (ts : List HToken) : Except Nat HState :=
  checkFromH V Q L hybrid lookahead B HState.init 0 ts

/-! ### Helper Lemmas on Intervals, Lists, Open-Valence Accounting, and Element Sums -/

theorem rawHInterval_some_iff (V : Vocab) (L : LookaheadBounds) (hybrid : Bool)
    (b : Budget) (s : HState) (lo hi : Int) :
    rawHInterval V L hybrid b s = some (lo, hi) ↔
      budgetWithin V L b s.elements = true ∧
      parityOK L b s = true ∧
      rawPhaseInterval V L hybrid b s = some (lo, hi) ∧
      0 ≤ lo ∧ lo ≤ hi := by
  unfold rawHInterval
  cases hbw : budgetWithin V L b s.elements <;> cases hpar : parityOK L b s
  · simp
  · simp
  · simp
  · simp only [Bool.not_true, Bool.false_or, Bool.false_eq_true, ↓reduceIte, true_and]
    cases hrp : rawPhaseInterval V L hybrid b s with
    | none => simp
    | some p =>
      obtain ⟨l0, h0⟩ := p
      dsimp only []
      by_cases hok : 0 ≤ l0 ∧ l0 ≤ h0
      · have hd : (decide (0 ≤ l0) && decide (l0 ≤ h0)) = true := by simp [hok]
        simp only [hd, ↓reduceIte, Option.some.injEq, Prod.mk.injEq]
        constructor
        · rintro ⟨rfl, rfl⟩; exact ⟨⟨rfl, rfl⟩, hok.1, hok.2⟩
        · rintro ⟨⟨rfl, rfl⟩, _, _⟩; exact ⟨rfl, rfl⟩
      · have hd : (decide (0 ≤ l0) && decide (l0 ≤ h0)) = false := by
          cases c1 : decide (0 ≤ l0) <;> cases c2 : decide (l0 ≤ h0)
          · rfl
          · rfl
          · rfl
          · exact absurd ⟨of_decide_eq_true c1, of_decide_eq_true c2⟩ hok
        simp only [hd, Bool.false_eq_true, ↓reduceIte, reduceCtorEq, false_iff]
        rintro ⟨heq, hh1, hh2⟩
        injection heq with hp0; injection hp0 with hl0 hh0; subst hl0; subst hh0
        exact hok ⟨hh1, hh2⟩

theorem lookaheadOK_iff_raw (V : Vocab) (L : LookaheadBounds) (hybrid : Bool) (b : Budget)
    (s : HState) :
    lookaheadOK V L hybrid b s = true ↔
      ∃ lo hi : Int,
        rawHInterval V L hybrid b s = some (lo, hi) ∧
        lo ≤ (b.hydrogens : Int) ∧ (b.hydrogens : Int) ≤ hi := by
  unfold lookaheadOK hInterval
  cases hraw : rawHInterval V L hybrid b s with
  | none => simp
  | some p =>
    obtain ⟨lo, hi⟩ := p
    have ⟨_, _, _, h0, hle⟩ := (rawHInterval_some_iff V L hybrid b s lo hi).1 hraw
    have hhi0 : 0 ≤ hi := Int.le_trans h0 hle
    dsimp only []
    constructor
    · intro h
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨lo, hi, rfl, by omega, by omega⟩
    · rintro ⟨lo', hi', heq, h1, h2⟩
      injection heq with hp; injection hp with hlo hhi; subst hlo; subst hhi
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      omega

theorem bodyInterval_some_iff (hybrid : Bool) (rem : Nat)
    (fCur fOpen fFrozen uRem lRem lo hi : Int) :
    bodyInterval hybrid rem fCur fOpen fFrozen uRem lRem = some (lo, hi) ↔
      ¬(0 < rem ∧ fOpen ≤ 0) ∧
      ((rem = 0 ∧ fOpen = 0 ∧ 0 ≤ fCur ∧ lo = fCur ∧ hi = fCur) ∨
       (¬(rem = 0 ∧ fOpen = 0) ∧
        0 ≤ fCur + uRem ∧
        lo = (if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
              else maxInt 0 (maxInt (fCur + lRem) (fFrozen + maxInt 0 (fOpen - 3 * (rem : Int))))) ∧
        hi = fCur + uRem ∧ lo ≤ hi)) := by
  unfold bodyInterval
  by_cases hdead : 0 < rem ∧ fOpen ≤ 0
  · simp [hdead]
  · have hd : (decide (0 < rem) && decide (fOpen ≤ 0)) = false := by
      cases c1 : decide (0 < rem) <;> cases c2 : decide (fOpen ≤ 0)
      · rfl
      · rfl
      · rfl
      · exact absurd ⟨of_decide_eq_true c1, of_decide_eq_true c2⟩ hdead
    simp only [hd, Bool.false_eq_true, ↓reduceIte, hdead, not_false_eq_true, true_and]
    by_cases hzero : rem = 0 ∧ fOpen = 0
    · simp only [hzero, decide_true, Bool.and_self, ↓reduceIte, true_and, not_true_eq_false, false_and, or_false]
      by_cases hfc : 0 ≤ fCur
      · simp [hfc, eq_comm]
      · simp [hfc]
    · have hz : (decide (rem = 0) && decide (fOpen = 0)) = false := by
        cases c1 : decide (rem = 0) <;> cases c2 : decide (fOpen = 0)
        · rfl
        · rfl
        · rfl
        · exact absurd ⟨of_decide_eq_true c1, of_decide_eq_true c2⟩ hzero
      simp only [hz, Bool.false_eq_true, ↓reduceIte]
      let hMax := fCur + uRem
      let hMin := if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
        else maxInt 0 (maxInt (fCur + lRem) (fFrozen + maxInt 0 (fOpen - 3 * (rem : Int))))
      have hz_false : ¬(rem = 0 ∧ fOpen = 0 ∧ 0 ≤ fCur ∧ lo = fCur ∧ hi = fCur) :=
        fun h => hzero ⟨h.1, h.2.1⟩
      by_cases hok : 0 ≤ hMax ∧ hMin ≤ hMax
      · have h3 : (decide (0 ≤ hMax) && decide (hMin ≤ hMax)) = true := by simp [hok]
        change (if (decide (0 ≤ hMax) && decide (hMin ≤ hMax)) = true then some (hMin, hMax) else none) =
            some (lo, hi) ↔ _
        simp only [h3, ↓reduceIte, Option.some.injEq, Prod.mk.injEq]
        constructor
        · rintro ⟨rfl, rfl⟩; exact .inr ⟨hzero, hok.1, rfl, rfl, hok.2⟩
        · rintro (h | ⟨_, _, rfl, rfl, _⟩)
          · exact absurd h hz_false
          · exact ⟨rfl, rfl⟩
      · have h3 : (decide (0 ≤ hMax) && decide (hMin ≤ hMax)) = false := by
          cases c1 : decide (0 ≤ hMax) <;> cases c2 : decide (hMin ≤ hMax)
          · rfl
          · rfl
          · rfl
          · exact absurd ⟨of_decide_eq_true c1, of_decide_eq_true c2⟩ hok
        change (if (decide (0 ≤ hMax) && decide (hMin ≤ hMax)) = true then some (hMin, hMax) else none) =
            some (lo, hi) ↔ _
        simp only [h3, Bool.false_eq_true, ↓reduceIte, reduceCtorEq, false_iff]
        rintro (h | ⟨_, hh1, rfl, rfl, hh2⟩)
        · exact hz_false h
        · exact hok ⟨hh1, hh2⟩

theorem maxInt_nonneg_left (y : Int) : 0 ≤ maxInt 0 y := by
  unfold maxInt; split <;> omega

theorem maxInt_le_iff (x y z : Int) : maxInt x y ≤ z ↔ x ≤ z ∧ y ≤ z := by
  unfold maxInt; split <;> omega

@[simp] theorem length_clearRange (bs : List Bool) (i k : Nat) :
    (clearRange bs i k).length = bs.length := by
  induction bs generalizing i k with
  | nil => rfl
  | cons b rest ih =>
    cases i with
    | zero => cases k <;> simp [clearRange, ih]
    | succ i => simp [clearRange, ih]

theorem nthBool_append_left {l r : List Bool} {i : Nat} (h : i < l.length) :
    nthBool (l ++ r) i = nthBool l i := by
  induction l generalizing i with
  | nil => simp at h
  | cons b bs ih =>
    cases i with
    | zero => rfl
    | succ i => simp only [List.cons_append, nthBool]; exact ih (by simpa using h)

theorem nthBool_append_right (l r : List Bool) (i : Nat) :
    nthBool (l ++ r) (l.length + i) = nthBool r i := by
  induction l with
  | nil => simp
  | cons b bs ih =>
    have : (b :: bs).length + i = (bs.length + i) + 1 := by simp; omega
    rw [this]; simp only [List.cons_append, nthBool]; exact ih

theorem nthBool_replicate_true {n i : Nat} (h : i < n) :
    nthBool (List.replicate n true) i = true := by
  induction n generalizing i with
  | zero => simp at h
  | succ n ih =>
    cases i with
    | zero => rfl
    | succ i => simp only [List.replicate_succ, nthBool]; exact ih (by omega)

theorem nthBool_replicate_false {n i : Nat} (h : n ≤ i) :
    nthBool (List.replicate n true) i = false := by
  induction n generalizing i with
  | zero => simp [nthBool]
  | succ n ih =>
    cases i with
    | zero => omega
    | succ i => simp only [List.replicate_succ, nthBool]; exact ih (by omega)

theorem sumOpen_le_sum (fs : List Nat) (bs : List Bool) : sumOpen fs bs ≤ fs.sum := by
  induction fs generalizing bs with
  | nil => simp [sumOpen]
  | cons f fs ih =>
    cases bs with
    | nil => simp [sumOpen]
    | cons b bs =>
      simp only [sumOpen, List.sum_cons]
      have := ih bs
      cases b <;> simp <;> omega

theorem sumOpen_append {f1 f2 : List Nat} {b1 b2 : List Bool} (h : f1.length = b1.length) :
    sumOpen (f1 ++ f2) (b1 ++ b2) = sumOpen f1 b1 + sumOpen f2 b2 := by
  induction f1 generalizing b1 with
  | nil =>
    cases b1 with
    | nil => simp [sumOpen]
    | cons => simp at h
  | cons f fs ih =>
    cases b1 with
    | nil => simp at h
    | cons b bs =>
      simp only [List.cons_append, sumOpen]
      rw [ih (by simpa using h)]
      omega

theorem sumOpen_replicate_true (fs : List Nat) :
    sumOpen fs (List.replicate fs.length true) = fs.sum := by
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.length_cons, List.replicate_succ, sumOpen, ↓reduceIte, List.sum_cons, ih]

theorem sumOpen_clearRange_le (fs : List Nat) (bs : List Bool) (start size : Nat) :
    ∃ dropped : Nat,
      sumOpen fs bs = sumOpen fs (clearRange bs start size) + dropped := by
  induction fs generalizing bs start size with
  | nil => exact ⟨0, rfl⟩
  | cons f fs ih =>
    cases bs with
    | nil => exact ⟨0, rfl⟩
    | cons b bs =>
      cases start with
      | zero =>
        cases size with
        | zero => exact ⟨0, by simp [clearRange]⟩
        | succ k =>
          obtain ⟨d, hd⟩ := ih bs 0 k
          cases b with
          | true =>
            refine ⟨f + d, ?_⟩
            simp only [sumOpen, clearRange, ↓reduceIte, Bool.false_eq_true]
            omega
          | false =>
            refine ⟨d, ?_⟩
            simp only [sumOpen, clearRange, Bool.false_eq_true, ↓reduceIte]
            omega
      | succ i =>
        obtain ⟨d, hd⟩ := ih bs i size
        refine ⟨d, ?_⟩
        simp only [sumOpen, clearRange]
        omega

theorem sumOpen_subAt_true {fs : List Nat} {bs : List Bool} {i o : Nat}
    (ho : o ≤ nth fs i) (hb : nthBool bs i = true) :
    sumOpen (subAt fs i o) bs + o = sumOpen fs bs := by
  induction fs generalizing bs i with
  | nil =>
    cases bs with
    | nil => cases hb
    | cons b bs =>
      cases i with
      | zero => simp [nth] at ho; subst ho; simp [subAt, sumOpen]
      | succ j => simp [nth] at ho; subst ho; simp [subAt, sumOpen]
  | cons f fs ih =>
    cases bs with
    | nil => cases hb
    | cons b bs =>
      cases i with
      | zero =>
        simp only [nth] at ho
        simp only [nthBool] at hb
        subst hb
        simp only [subAt, sumOpen, ↓reduceIte]
        omega
      | succ i =>
        simp only [nth] at ho
        simp only [nthBool] at hb
        simp only [subAt, sumOpen]
        have := ih ho hb
        omega

theorem sumOpen_subAt_false {fs : List Nat} {bs : List Bool} {i o : Nat}
    (hb : nthBool bs i = false) :
    sumOpen (subAt fs i o) bs = sumOpen fs bs := by
  induction fs generalizing bs i with
  | nil => rfl
  | cons f fs ih =>
    cases bs with
    | nil => cases subAt (f :: fs) i o <;> rfl
    | cons b bs =>
      cases i with
      | zero =>
        simp only [nthBool] at hb
        subst hb
        simp [subAt, sumOpen]
      | succ i =>
        simp only [nthBool] at hb
        simp [subAt, sumOpen, ih hb]

theorem nth_le_sum (l : List Nat) (i : Nat) : nth l i ≤ l.sum := by
  induction l generalizing i with
  | nil => simp
  | cons x xs ih =>
    cases i with
    | zero => simp [nth]
    | succ i => simp only [nth, List.sum_cons]; have := ih i; omega

theorem pos_of_nth_ge {l : List Nat} {bs : List Bool} {i o : Nat}
    (ho : 1 ≤ o) (hf : o ≤ nth l i) (hb : nthBool bs i = true) :
    0 < sumOpen l bs := by
  induction l generalizing bs i with
  | nil => simp [nth] at hf; omega
  | cons f fs ih =>
    cases bs with
    | nil => cases hb
    | cons b bs =>
      cases i with
      | zero =>
        simp only [nth] at hf
        simp only [nthBool] at hb
        subst hb
        simp only [sumOpen, ↓reduceIte]
        omega
      | succ i =>
        simp only [nth] at hf
        simp only [nthBool] at hb
        have := ih hf hb
        simp only [sumOpen]
        omega

/-! ### Sums over `Nodup` Element Alphabets -/

private theorem count_cons_of_ne {x y : Nat} (xs : List Nat) (h : x ≠ y) :
    (x :: xs).count y = xs.count y := by
  simp [h]

theorem sum_count_nodup {α : List Nat} (hnd : α.Nodup) (els : List Nat)
    (hin : ∀ e ∈ els, e ∈ α) :
    (α.map (fun e => els.count e)).sum = els.length := by
  induction els with
  | nil =>
    have : ∀ l : List Nat, (l.map (fun (_ : Nat) => 0)).sum = 0 := by
      intro l; induction l <;> simp_all
    simpa using this α
  | cons x xs ih =>
    have hx : x ∈ α := hin x (List.mem_cons_self ..)
    have hxs : ∀ e ∈ xs, e ∈ α := fun e he => hin e (List.mem_cons_of_mem _ he)
    have step : ∀ {l : List Nat}, l.Nodup → x ∈ l →
        (l.map (fun e => (x :: xs).count e)).sum =
          (l.map (fun e => xs.count e)).sum + 1 := by
      intro l hl hxl
      induction l with
      | nil => cases hxl
      | cons y ys ihl =>
        rw [List.nodup_cons] at hl
        simp only [List.mem_cons] at hxl
        rcases hxl with rfl | hmem
        · have hnot : ∀ z ∈ ys, (x :: xs).count z = xs.count z := fun z hz =>
            count_cons_of_ne xs (by intro h; subst h; exact hl.1 hz)
          have hmap : ys.map (fun e => (x :: xs).count e) = ys.map (fun e => xs.count e) :=
            List.map_congr_left hnot
          rw [List.map_cons, List.sum_cons, List.count_cons_self, hmap, List.map_cons, List.sum_cons]
          omega
        · have hne : x ≠ y := fun h => hl.1 (h ▸ hmem)
          rw [List.map_cons, List.sum_cons, count_cons_of_ne xs hne,
            List.map_cons, List.sum_cons, ihl hl.2 hmem]
          omega
    rw [step hnd hx, ih hxs]; simp

theorem sum_weighted_int_nodup {α : List Nat} (hnd : α.Nodup) (els : List Nat) (w : Nat → Int)
    (hin : ∀ e ∈ els, e ∈ α) :
    (α.map (fun e => w e * (els.count e : Int))).sum = (els.map w).sum := by
  induction els with
  | nil =>
    have : ∀ l : List Nat, (l.map (fun e => w e * (0 : Int))).sum = 0 := by
      intro l; induction l <;> simp_all
    simpa using this α
  | cons x xs ih =>
    have hx : x ∈ α := hin x (List.mem_cons_self ..)
    have hxs : ∀ e ∈ xs, e ∈ α := fun e he => hin e (List.mem_cons_of_mem _ he)
    have step : ∀ {l : List Nat}, l.Nodup → x ∈ l →
        (l.map (fun e => w e * ((x :: xs).count e : Int))).sum =
          w x + (l.map (fun e => w e * (xs.count e : Int))).sum := by
      intro l hl hxl
      induction l with
      | nil => cases hxl
      | cons y ys ihl =>
        rw [List.nodup_cons] at hl
        simp only [List.mem_cons] at hxl
        rcases hxl with rfl | hmem
        · have hnot : ∀ z ∈ ys,
              w z * ((x :: xs).count z : Int) = w z * (xs.count z : Int) := by
            intro z hz
            rw [count_cons_of_ne xs (by intro h; subst h; exact hl.1 hz)]
          have hmap := List.map_congr_left hnot
          rw [List.map_cons, List.sum_cons, List.count_cons_self, hmap, List.map_cons, List.sum_cons]
          have : w x * ((xs.count x + 1 : Nat) : Int) = w x * (xs.count x : Int) + w x := by
            simp [Int.mul_add]
          rw [this]; omega
        · have hne : x ≠ y := fun h => hl.1 (h ▸ hmem)
          rw [List.map_cons, List.sum_cons, count_cons_of_ne xs hne,
            List.map_cons, List.sum_cons, ihl hl.2 hmem]
          omega
    rw [step hnd hx, ih hxs]; simp

theorem sum_weighted_nat_nodup {α : List Nat} (hnd : α.Nodup) (els : List Nat) (w : Nat → Nat)
    (hin : ∀ e ∈ els, e ∈ α) :
    (α.map (fun e => w e * els.count e)).sum = (els.map w).sum := by
  induction els with
  | nil =>
    have : ∀ l : List Nat, (l.map (fun e => w e * 0)).sum = 0 := by
      intro l; induction l <;> simp_all
    simpa using this α
  | cons x xs ih =>
    have hx : x ∈ α := hin x (List.mem_cons_self ..)
    have hxs : ∀ e ∈ xs, e ∈ α := fun e he => hin e (List.mem_cons_of_mem _ he)
    have step : ∀ {l : List Nat}, l.Nodup → x ∈ l →
        (l.map (fun e => w e * (x :: xs).count e)).sum =
          w x + (l.map (fun e => w e * xs.count e)).sum := by
      intro l hl hxl
      induction l with
      | nil => cases hxl
      | cons y ys ihl =>
        rw [List.nodup_cons] at hl
        simp only [List.mem_cons] at hxl
        rcases hxl with rfl | hmem
        · have hnot : ∀ z ∈ ys, w z * (x :: xs).count z = w z * xs.count z := by
            intro z hz
            rw [count_cons_of_ne xs (by intro h; subst h; exact hl.1 hz)]
          have hmap := List.map_congr_left hnot
          rw [List.map_cons, List.sum_cons, List.count_cons_self, hmap, List.map_cons, List.sum_cons,
            Nat.mul_add, Nat.mul_one]
          omega
        · have hne : x ≠ y := fun h => hl.1 (h ▸ hmem)
          rw [List.map_cons, List.sum_cons, count_cons_of_ne xs hne,
            List.map_cons, List.sum_cons, ihl hl.2 hmem]
          omega
    rw [step hnd hx, ih hxs]; simp

theorem remAtoms_append {L : LookaheadBounds} (hnd : L.alphabet.Nodup) {b : Budget}
    {els mels : List Nat}
    (hfit : ∀ e, mels.count e + els.count e ≤ b.count e)
    (hin : ∀ e ∈ mels, e ∈ L.alphabet) :
    remAtoms L b els = remAtoms L b (els ++ mels) + mels.length := by
  unfold remAtoms remCount
  have hsplit : ∀ l : List Nat,
      (l.map (fun e => b.count e - els.count e)).sum =
        (l.map (fun e => b.count e - (els ++ mels).count e)).sum +
        (l.map (fun e => mels.count e)).sum := by
    intro l
    induction l with
    | nil => rfl
    | cons e es ih =>
      have he := hfit e
      have hc : (els ++ mels).count e = els.count e + mels.count e := List.count_append
      rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons,
        List.map_cons, List.sum_cons, ih, hc]
      omega
  rw [hsplit, sum_count_nodup hnd mels hin]

theorem remWeightedInt_append {L : LookaheadBounds} (hnd : L.alphabet.Nodup) {b : Budget}
    {els mels : List Nat} (w : Nat → Int)
    (hfit : ∀ e, mels.count e + els.count e ≤ b.count e)
    (hin : ∀ e ∈ mels, e ∈ L.alphabet) :
    remWeightedInt L b els w =
      remWeightedInt L b (els ++ mels) w + (mels.map w).sum := by
  unfold remWeightedInt remCount
  have hsplit : ∀ l : List Nat,
      (l.map (fun e => w e * ((b.count e - els.count e : Nat) : Int))).sum =
        (l.map (fun e => w e * ((b.count e - (els ++ mels).count e : Nat) : Int))).sum +
        (l.map (fun e => w e * (mels.count e : Int))).sum := by
    intro l
    induction l with
    | nil => rfl
    | cons e es ih =>
      have he := hfit e
      have hc : (els ++ mels).count e = els.count e + mels.count e := List.count_append
      have hcast : ((b.count e - els.count e : Nat) : Int) =
          ((b.count e - (els.count e + mels.count e) : Nat) : Int) + (mels.count e : Int) := by
        omega
      rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons,
        List.map_cons, List.sum_cons, ih, hc, hcast, Int.mul_add]
      omega
  rw [hsplit, sum_weighted_int_nodup hnd mels w hin]

theorem remWeightedNat_append {L : LookaheadBounds} (hnd : L.alphabet.Nodup) {b : Budget}
    {els mels : List Nat} (w : Nat → Nat)
    (hfit : ∀ e, mels.count e + els.count e ≤ b.count e)
    (hin : ∀ e ∈ mels, e ∈ L.alphabet) :
    remWeightedNat L b els w =
      remWeightedNat L b (els ++ mels) w + (mels.map w).sum := by
  unfold remWeightedNat remCount
  have hsplit : ∀ l : List Nat,
      (l.map (fun e => w e * (b.count e - els.count e))).sum =
        (l.map (fun e => w e * (b.count e - (els ++ mels).count e))).sum +
        (l.map (fun e => w e * mels.count e)).sum := by
    intro l
    induction l with
    | nil => rfl
    | cons e es ih =>
      have he := hfit e
      have hc : (els ++ mels).count e = els.count e + mels.count e := List.count_append
      have hsub : b.count e - els.count e =
          (b.count e - (els.count e + mels.count e)) + mels.count e := by omega
      rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons,
        List.map_cons, List.sum_cons, ih, hc, hsub, Nat.mul_add]
      omega
  rw [hsplit, sum_weighted_nat_nodup hnd mels w hin]

theorem remWeightedInt_eq_zero_of_remAtoms_zero {L : LookaheadBounds} {b : Budget}
    {els : List Nat} (w : Nat → Int) (h : remAtoms L b els = 0) :
    remWeightedInt L b els w = 0 := by
  have go : ∀ l : List Nat,
      (l.map (fun e => remCount b els e)).sum = 0 →
      (l.map (fun e => w e * (remCount b els e : Int))).sum = 0 := by
    intro l hl
    induction l with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons] at hl ⊢
      have hx0 : remCount b els x = 0 := by omega
      rw [hx0, ih (by omega)]
      simp
  exact go L.alphabet h

theorem remWeightedNat_eq_zero_of_all_eq {L : LookaheadBounds} {b : Budget}
    {els : List Nat} (w : Nat → Nat) (h : ∀ e, els.count e = b.count e) :
    remWeightedNat L b els w = 0 := by
  have go : ∀ l : List Nat, (l.map (fun e => w e * (b.count e - els.count e))).sum = 0 := by
    intro l
    induction l with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, h x, Nat.sub_self, Nat.mul_zero, Nat.zero_add]
      exact ih
  exact go L.alphabet

theorem remAtoms_eq_zero_of_all_eq {L : LookaheadBounds} {b : Budget}
    {els : List Nat} (h : ∀ e, els.count e = b.count e) :
    remAtoms L b els = 0 := by
  have go : ∀ l : List Nat, (l.map (fun e => b.count e - els.count e)).sum = 0 := by
    intro l
    induction l with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, h x, Nat.sub_self, Nat.zero_add]
      exact ih
  exact go L.alphabet

/-! ### Machine Invariants on `HState` -/

def HPhaseInv (V : Vocab) (B : Option Budget) (s : HState) : Prop :=
  match s.phase with
  | .start => s = HState.init
  | .body => s.stack ≠ []
  | .afterAtom a => s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ nth s.free (s.top.1 + a)
  | .afterBond a o =>
      s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a)
  | .afterMotif a o m =>
      s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a) ∧
        m < V.size ∧ fits B s.elements (motifAt V m) = true ∧
        ∃ b, b < (motifAt V m).size ∧ o ≤ nth (motifAt V m).free b
  | .done => s.stack = [] ∧ finishedH B s = true

structure HInv (V : Vocab) (Q : ChargeTable) (B : Option Budget) (s : HState) : Prop where
  phase : HPhaseInv V B s
  free_len : s.free.length = s.natoms
  open_len : s.inOpen.length = s.natoms
  frames : ∀ f ∈ s.stack, f.1 + f.2 ≤ s.natoms
  top_open : ∀ f ∈ s.stack, ∀ a, a < f.2 → nthBool s.inOpen (f.1 + a) = true
  open_in_stack : ∀ i, nthBool s.inOpen i = true → ∃ f ∈ s.stack, f.1 ≤ i ∧ i < f.1 + f.2
  stack_disjoint : s.stack.Pairwise (fun f g => f.1 + f.2 ≤ g.1 ∨ g.1 + g.2 ≤ f.1)
  budget : ∀ b, B = some b → ∀ e, s.elements.count e ≤ b.count e
  dipolar : DipolarVocabWF V Q → s.charges.length = s.natoms ∧ s.charges.sum = 0

theorem HInv.init (V : Vocab) (Q : ChargeTable) (B : Option Budget) :
    HInv V Q B HState.init :=
  { phase := rfl
    free_len := rfl
    open_len := rfl
    frames := by simp [HState.init]
    top_open := by simp [HState.init]
    open_in_stack := by intro i hi; simp [HState.init, nthBool] at hi
    stack_disjoint := List.Pairwise.nil
    budget := by simp [HState.init]
    dipolar := fun _ => ⟨rfl, rfl⟩ }

theorem finishedH_some_iff (b : Budget) (s : HState) :
    finishedH (some b) s = true ↔
      (∀ e, s.elements.count e = b.count e) ∧ s.free.sum = b.hydrogens := by
  simp only [finishedH, Bool.and_eq_true, List.all_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨fun e => ?_, h2⟩
    by_cases he : e ∈ s.elements ++ b.target.map Prod.fst
    · exact h1 e he
    · rw [List.mem_append, not_or] at he
      rw [List.count_eq_zero_of_not_mem he.1]
      exact (targetCount_eq_zero he.2).symm
  · rintro ⟨h1, h2⟩; exact ⟨fun e _ => h1 e, h2⟩

theorem nthBool_clearRange_outside (bs : List Bool) (start size i : Nat)
    (hout : i < start ∨ start + size ≤ i) :
    nthBool (clearRange bs start size) i = nthBool bs i := by
  induction bs generalizing start size i with
  | nil => rfl
  | cons b bs ih =>
    cases start with
    | zero =>
      cases size with
      | zero => simp [clearRange]
      | succ k =>
        cases i with
        | zero => omega
        | succ j =>
          simp only [clearRange, nthBool]
          exact ih 0 k j (by omega)
    | succ st =>
      cases i with
      | zero => simp [clearRange, nthBool]
      | succ j =>
        simp only [clearRange, nthBool]
        exact ih st size j (by omega)

theorem nthBool_clearRange_inside (bs : List Bool) (start size i : Nat)
    (hin : start ≤ i ∧ i < start + size) :
    nthBool (clearRange bs start size) i = false := by
  induction bs generalizing start size i with
  | nil => rfl
  | cons b bs ih =>
    cases start with
    | zero =>
      cases size with
      | zero => omega
      | succ k =>
        cases i with
        | zero => simp [clearRange, nthBool]
        | succ j =>
          simp only [clearRange, nthBool]
          exact ih 0 k j (by omega)
    | succ st =>
      cases i with
      | zero => omega
      | succ j =>
        simp only [clearRange, nthBool]
        exact ih st size j (by omega)

theorem HInv.step {V : Vocab} {Q : ChargeTable} {hybrid : Bool} {B : Option Budget}
    {s : HState} {t : HToken} (hV : VocabWF V)
    (hi : HInv V Q B s) (hal : allowedBase V hybrid B s t = true) :
    HInv V Q B (applyH V Q s t) := by
  unfold allowedBase at hal
  split at hal
  next m hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨hm, hfit⟩ := hal
    have hinit : s = HState.init := by have := hi.phase; simpa [HPhaseInv, hp] using this
    subst hinit
    have hmwf := hV m hm
    have hinit_n : HState.init.natoms = 0 := rfl
    simp only [applyH, startMotifH, hinit_n]
    simp only [HState.init, List.nil_append]
    refine
      { phase := by simp [HPhaseInv]
        free_len := by simp [HState.natoms, Motif.size, hmwf.free_len]
        open_len := by simp [HState.natoms, Motif.size]
        frames := by
          intro f hf
          simp only [List.mem_singleton] at hf; subst hf
          simp [HState.natoms, Motif.size]
        top_open := by
          intro f hf a ha
          simp only [List.mem_singleton] at hf; subst hf
          simpa using nthBool_replicate_true ha
        open_in_stack := by
          intro i hio
          refine ⟨(0, (motifAt V m).size), by simp, Nat.zero_le _, ?_⟩
          apply Nat.lt_of_not_le; intro hge
          have hge' : (motifAt V m).size ≤ i := by simpa using hge
          have hfalse := nthBool_replicate_false hge'
          simp only [] at hio
          rw [hfalse] at hio; exact absurd hio (by decide)
        stack_disjoint := List.pairwise_singleton _ _
        budget := fits_count (els := []) hfit (by simp)
        dipolar := fun hQ => by
          obtain ⟨hl, hs⟩ := hQ m hm
          exact ⟨by simpa [HState.natoms, Motif.size] using hl, hs⟩ }
  next hp =>
    simp only [applyH, hp, popFrameH]
    have hne : s.stack ≠ [] := by have := hi.phase; simpa [HPhaseInv, hp] using this
    cases hst : s.stack with
    | nil => exact absurd hst hne
    | cons top rest =>
      have hpw := hi.stack_disjoint
      rw [hst, List.pairwise_cons] at hpw
      have htop_eq : s.top = top := by simp [HState.top, hst]
      refine
        { phase := by
            cases hrest : rest with
            | nil =>
              have hfin : finishedH B s = true := by simpa [hst, hrest] using hal
              simpa [List.tail_cons, HPhaseInv, finishedH] using hfin
            | cons g gs =>
              simp [List.tail_cons, HPhaseInv]
          free_len := hi.free_len
          open_len := by simp only [HState.natoms, length_clearRange]; exact hi.open_len
          frames := fun f hf =>
            hi.frames f (by rw [hst]; exact List.mem_cons_of_mem _ (by simpa using hf))
          top_open := by
            intro f hf a ha
            simp only [List.tail_cons] at hf
            have hdisj := hpw.1 f hf
            rw [htop_eq, nthBool_clearRange_outside _ _ _ _ (by omega)]
            exact hi.top_open f (by rw [hst]; exact List.mem_cons_of_mem _ hf) a ha
          open_in_stack := by
            intro i hio
            rw [htop_eq] at hio
            by_cases hin : top.1 ≤ i ∧ i < top.1 + top.2
            · rw [nthBool_clearRange_inside _ _ _ _ hin] at hio
              exact absurd hio (by decide)
            · rw [nthBool_clearRange_outside _ _ _ _ (by omega)] at hio
              obtain ⟨f, hf, hfi⟩ := hi.open_in_stack i hio
              rw [hst, List.mem_cons] at hf
              rcases hf with rfl | hf
              · exact absurd hfi hin
              · exact ⟨f, by simpa using hf, hfi⟩
          stack_disjoint := by simpa using hpw.2
          budget := hi.budget
          dipolar := hi.dipolar }
  next a hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    have hne : s.stack ≠ [] := by intro h; simp [HState.top, h] at hal
    simp only [applyH, hp, HState.setPhase]
    exact { hi with phase := show _ ∧ _ ∧ _ from ⟨hne, hal.1, hal.2⟩ }
  next a o hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    have hpa : s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ nth s.free (s.top.1 + a) := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    simp only [applyH, hp, HState.setPhase]
    exact { hi with phase := show _ ∧ _ ∧ _ ∧ _ ∧ _ from ⟨hpa.1, hpa.2.1, hal.1.1, hal.1.2, hal.2⟩ }
  next a o m hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨hne, ha, ho1, ho3, hfo⟩ :
        s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a) := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    simp only [applyH, hp, HState.setPhase]
    exact { hi with phase := show _ ∧ _ ∧ _ ∧ _ ∧ _ ∧ _ ∧ _ ∧ _ from
      ⟨hne, ha, ho1, ho3, hfo, hal.1.1, hal.2, (hasEntry_iff _ _).1 hal.1.2⟩ }
  next a o back hp =>
    have hpb : s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a) := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    simp only [applyH, hp, closeRingH]
    exact
      { hi with
        phase := show s.stack ≠ [] from hpb.1
        free_len := by simp only [HState.natoms, length_subAt]; exact hi.free_len }
  next a o m b hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨hne, ha, ho1, ho3, hfo, hm, hfit, hentry⟩ :
        s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a) ∧
        m < V.size ∧ fits B s.elements (motifAt V m) = true ∧
        ∃ b0, b0 < (motifAt V m).size ∧ o ≤ nth (motifAt V m).free b0 := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    have hmwf := hV m hm
    simp only [applyH, hp, attachH]
    refine
      { phase := by simp [HPhaseInv]
        free_len := by simp [HState.natoms, Motif.size, length_subAt, hi.free_len, hmwf.free_len]
        open_len := by simp [HState.natoms, Motif.size, hi.open_len]
        frames := by
          intro f hf
          simp only [List.mem_cons] at hf
          simp only [HState.natoms, List.length_append]
          rcases hf with rfl | hf
          · exact Nat.le_refl _
          · have := hi.frames f hf; unfold HState.natoms at this; omega
        top_open := by
          intro f hf x hx
          simp only [List.mem_cons] at hf
          rcases hf with rfl | hf
          · rw [← hi.open_len, nthBool_append_right]
            exact nthBool_replicate_true hx
          · have hfx : f.1 + x < s.inOpen.length := by
              rw [hi.open_len]; have := hi.frames f hf; omega
            rw [nthBool_append_left hfx]
            exact hi.top_open f hf x hx
        open_in_stack := by
          intro i hio
          by_cases hlt : i < s.inOpen.length
          · rw [nthBool_append_left hlt] at hio
            obtain ⟨f, hf, hfi⟩ := hi.open_in_stack i hio
            exact ⟨f, List.mem_cons_of_mem _ hf, hfi⟩
          · obtain ⟨k, rfl⟩ : ∃ k, i = s.inOpen.length + k := ⟨i - s.inOpen.length, by omega⟩
            rw [nthBool_append_right] at hio
            have hk : k < (motifAt V m).size := by
              apply Nat.lt_of_not_le; intro hge
              have hfalse := nthBool_replicate_false hge
              rw [hfalse] at hio; exact absurd hio (by decide)
            rw [hi.open_len]
            exact ⟨(s.natoms, (motifAt V m).size), List.mem_cons_self .., by omega, by omega⟩
        stack_disjoint := by
          rw [List.pairwise_cons]
          refine ⟨fun f hf => .inr (hi.frames f hf), hi.stack_disjoint⟩
        budget := fits_count hfit hi.budget
        dipolar := fun hQ => by
          obtain ⟨hl0, hs0⟩ := hi.dipolar hQ
          obtain ⟨hlm, hsm⟩ := hQ m hm
          refine ⟨by simp [HState.natoms, Motif.size, hl0, hlm], ?_⟩
          rw [List.sum_append, hs0, hsm]; rfl }
  next => exact absurd hal (by simp)

/-- Every molecule accepted by the dipolar-extended hybrid machine has exact zero net charge. -/
theorem AcceptedBase.netCharge_zero {V : Vocab} {Q : ChargeTable} {hybrid : Bool}
    {B : Option Budget} {ts : List HToken} {s : HState}
    (hV : VocabWF V) (hQ : DipolarVocabWF V Q)
    (hAcc : AcceptedBase V Q hybrid B ts s) :
    s.charges.length = s.natoms ∧ s.charges.sum = 0 := by
  obtain ⟨hRun, _⟩ := hAcc
  have go : ∀ {s0 : HState} {xs : List HToken},
      HInv V Q B s0 → runBase V Q hybrid B s0 xs = some s → HInv V Q B s := by
    intro s0 xs hi hr
    induction xs generalizing s0 with
    | nil => simp [runBase] at hr; subst hr; exact hi
    | cons t xs ih =>
      simp only [runBase, stepBase] at hr
      by_cases hal : allowedBase V hybrid B s0 t = true
      · simp only [hal, ↓reduceIte] at hr
        exact ih (hi.step hV hal) hr
      · simp [hal] at hr
  exact (go (HInv.init V Q B) hRun).dipolar hQ

/-! ### Core Soundness Proof: Backward Monotonicity & Completeness of Lookahead Pruning -/

private theorem budgetWithin_of_after {V : Vocab} {L : LookaheadBounds} {b : Budget}
    {els mels : List Nat} {m : Nat} (hm : m < V.size) (hmeq : mels = (motifAt V m).elements)
    (hB : BoundsWF V L) (hle : ∀ e, els.count e ≤ b.count e)
    (hafter : budgetWithin V L b (els ++ mels) = true) :
    budgetWithin V L b els = true := by
  unfold budgetWithin at hafter ⊢
  rw [List.all_eq_true] at hafter ⊢
  intro e _
  have h1 : decide (els.count e ≤ b.count e) = true := decide_eq_true (hle e)
  simp only [h1, Bool.true_and]
  by_cases hrem : b.count e - els.count e = 0
  · simp [hrem]
  · by_cases hme : e ∈ mels
    · have hin_a : decide (e ∈ L.alphabet) = true := decide_eq_true (hB.elems_in m hm e (hmeq ▸ hme))
      have hp_v : elemPresent V e = true := by
        unfold elemPresent; rw [List.any_eq_true]
        exact ⟨m, List.mem_range.2 hm, List.contains_iff_mem.2 (hmeq ▸ hme)⟩
      simp [hin_a, hp_v]
    · have hcnt0 : mels.count e = 0 := List.count_eq_zero_of_not_mem hme
      have he_in : e ∈ (els ++ mels) ++ b.target.map Prod.fst := by
        have hpos : 0 < b.count e := by omega
        apply List.mem_append_right
        exact Classical.byContradiction fun hnot => by
          have := targetCount_eq_zero hnot
          unfold Budget.count at hpos
          omega
      have ha := hafter e he_in
      have hce : (els ++ mels).count e = els.count e := by rw [List.count_append, hcnt0]; omega
      rw [hce] at ha
      simp only [Bool.and_eq_true] at ha
      exact ha.2

private theorem canCloseFrom_of_witness {s : HState} {src back o : Nat}
    (ho1 : 1 ≤ o) (hb_lt : back < s.natoms)
    (hne : s.natoms - 1 - back ≠ src)
    (hfs : o ≤ nth s.free src)
    (hfd : o ≤ nth s.free (s.natoms - 1 - back))
    (hnb : hasBond s.bonds src (s.natoms - 1 - back) = false) :
    canCloseFrom s src o = true ∧ canCloseFrom s src 1 = true := by
  have hdst_lt : s.natoms - 1 - back < s.natoms := by omega
  constructor
  · unfold canCloseFrom
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true, List.mem_range]
    exact ⟨hfs, s.natoms - 1 - back, hdst_lt, ⟨hne, hfd⟩, by simp [hnb]⟩
  · unfold canCloseFrom
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true, List.mem_range]
    exact ⟨by omega, s.natoms - 1 - back, hdst_lt, ⟨hne, by omega⟩, by simp [hnb]⟩

private theorem canCloseFrom_mono {s : HState} {src o : Nat} (ho1 : 1 ≤ o)
    (h : canCloseFrom s src o = true) : canCloseFrom s src 1 = true := by
  unfold canCloseFrom at h ⊢
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true, List.mem_range] at h ⊢
  obtain ⟨hfs, dst, hlt, ⟨hne, hfd⟩, hnb⟩ := h
  exact ⟨by omega, dst, hlt, ⟨hne, by omega⟩, hnb⟩

/-- At `.done`, any valid finished state satisfies `lookaheadOK`. -/
theorem lookaheadOK_of_done {V : Vocab} {Q : ChargeTable} {L : LookaheadBounds}
    {hybrid : Bool} {b : Budget} {s : HState}
    (hi : HInv V Q (some b) s) (hd : s.phase = .done) :
    lookaheadOK V L hybrid b s = true := by
  rw [lookaheadOK_iff_raw]
  have hdone : s.stack = [] ∧ finishedH (some b) s = true := by
    have := hi.phase; simpa [HPhaseInv, hd] using this
  obtain ⟨_, hfin⟩ := hdone
  obtain ⟨hcnt, hsum⟩ := (finishedH_some_iff b s).1 hfin
  have hbw : budgetWithin V L b s.elements = true := by
    unfold budgetWithin; rw [List.all_eq_true]
    intro e _
    simp [hcnt e]
  have hpar : parityOK L b s = true := by
    unfold parityOK
    cases L.parity with
    | none => rfl
    | some p =>
      have hp_ne : (s.phase == .start) = false := by simp [hd]
      simp [hp_ne, remWeightedNat_eq_zero_of_all_eq p hcnt, hsum]
  have hrem0 : remAtoms L b s.elements = 0 := remAtoms_eq_zero_of_all_eq hcnt
  refine ⟨(b.hydrogens : Int), (b.hydrogens : Int), ?_, Int.le_refl _, Int.le_refl _⟩
  rw [rawHInterval_some_iff]
  refine ⟨hbw, hpar, ?_, by omega, Int.le_refl _⟩
  unfold rawPhaseInterval
  simp [hd, hrem0, hsum]

private theorem isEmpty_eq_false_of_ne_nil {α : Type} {xs : List α} (h : xs ≠ []) :
    xs.isEmpty = false := by
  cases xs with
  | nil => contradiction
  | cons _ _ => rfl

/-- **One-Step Backward Monotonicity**: if `t` is allowed from `s` and `applyH V Q s t`
satisfies `lookaheadOK`, then `s` satisfies `lookaheadOK`. -/
theorem lookaheadOK_step_backward {V : Vocab} {Q : ChargeTable} {L : LookaheadBounds}
    {hybrid : Bool} {b : Budget} {s : HState} {t : HToken}
    (hV : VocabWF V) (hL : BoundsWF V L)
    (hi : HInv V Q (some b) s)
    (hal : allowedBase V hybrid (some b) s t = true)
    (hs' : lookaheadOK V L hybrid b (applyH V Q s t) = true) :
    lookaheadOK V L hybrid b s = true := by
  have hi' := hi.step hV hal
  rw [lookaheadOK_iff_raw] at hs' ⊢
  obtain ⟨lo', hi_b', hraw', hlo', hhi'⟩ := hs'
  obtain ⟨hbw', hpar', hrp', h0_lo', hle_lh'⟩ :=
    (rawHInterval_some_iff V L hybrid b (applyH V Q s t) lo' hi_b').1 hraw'
  unfold allowedBase at hal
  split at hal
  -- 1. Start + MOTIF m -> Body
  next m hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨hm, _⟩ := hal
    have hinit : s = HState.init := by have := hi.phase; simpa [HPhaseInv, hp] using this
    subst hinit
    have hmwf := hV m hm
    have hinit_n : HState.init.natoms = 0 := rfl
    dsimp only [applyH, startMotifH] at hbw' hpar' hrp' hi'
    rw [hinit_n] at hbw' hpar' hrp' hi'
    simp only [HState.init, List.nil_append] at hbw' hpar' hrp' hi'
    have hbw0 : budgetWithin V L b [] = true :=
      budgetWithin_of_after hm rfl hL (by simp) hbw'
    have hfit_all : ∀ e, (motifAt V m).elements.count e + ([] : List Nat).count e ≤ b.count e := by
      simpa using hi'.budget b rfl
    have hpar0 : parityOK L b HState.init = true := by
      unfold parityOK at hpar' ⊢
      cases hlp : L.parity with
      | none => rfl
      | some p =>
        have hp1 : (Phase.body == Phase.start) = false := rfl
        have hp0 : (HState.init.phase == Phase.start) = true := rfl
        rw [hlp] at hpar'
        rw [hp1] at hpar'
        rw [hp0]
        simp only [Bool.false_eq_true, ↓reduceIte, HState.init, Nat.zero_add] at hpar' ⊢
        rw [beq_iff_eq] at hpar' ⊢
        have hrem_p := remWeightedNat_append hL.nodup (els := []) p hfit_all (hL.elems_in m hm)
        simp only [List.nil_append] at hrem_p
        have hmpar := hL.par p hlp m hm
        unfold motifSumNat at hmpar
        omega
    have hrem_a := remAtoms_append hL.nodup (els := []) hfit_all (hL.elems_in m hm)
    have hrem_u := remWeightedInt_append hL.nodup (els := []) L.u hfit_all (hL.elems_in m hm)
    have hrem_l := remWeightedInt_append hL.nodup (els := []) L.lTree hfit_all (hL.elems_in m hm)
    simp only [List.nil_append] at hrem_a hrem_u hrem_l
    have hmpos : 0 < (motifAt V m).elements.length := hmwf.pos
    have hub := hL.ub m hm
    have hlb0 := hL.lb0 m hm
    unfold motifSumInt at hub hlb0
    have hopen_eq : sumOpen (motifAt V m).free (List.replicate (motifAt V m).size true) =
        (motifAt V m).free.sum := by
      rw [hmwf.free_len.symm]; exact sumOpen_replicate_true _
    unfold rawPhaseInterval at hrp'
    simp only [HState.openFree, hopen_eq] at hrp'
    rw [bodyInterval_some_iff] at hrp'
    let uRem0 := remWeightedInt L b [] L.u
    let lRem0 := remWeightedInt L b [] L.lTree
    let hMax0 : Int := 2 + uRem0
    let hMin0 : Int := if hybrid then 0 else maxInt 0 lRem0
    have h0_min : 0 ≤ hMin0 := by
      dsimp [hMin0]; split
      · omega
      · exact maxInt_nonneg_left _
    have h_hi : (b.hydrogens : Int) ≤ hMax0 := by
      rcases hrp'.2 with ⟨hr0, _, _, _, rfl⟩ | ⟨_, _, _, rfl, _⟩
      · have hu0 := remWeightedInt_eq_zero_of_remAtoms_zero L.u hr0
        dsimp [hMax0, uRem0]; omega
      · dsimp [hMax0, uRem0]; omega
    have h_lo : hMin0 ≤ (b.hydrogens : Int) := by
      dsimp [hMin0]
      by_cases hhyb : hybrid = true
      · simp only [hhyb, ↓reduceIte]; omega
      · have hhf : hybrid = false := Bool.eq_false_iff.mpr hhyb
        simp only [hhf, Bool.false_eq_true, ↓reduceIte]
        rw [maxInt_le_iff]
        refine ⟨by omega, ?_⟩
        rcases hrp'.2 with ⟨hr0, _, _, rfl, _⟩ | ⟨_, _, hlo_eq, _, _⟩
        · have hl0 := remWeightedInt_eq_zero_of_remAtoms_zero L.lTree hr0
          dsimp [lRem0]; omega
        · subst hlo_eq
          simp only [hhf, Bool.false_eq_true, ↓reduceIte] at hlo'
          rw [maxInt_le_iff] at hlo'
          rw [maxInt_le_iff] at hlo'
          have := hlo'.2.1
          dsimp [lRem0]; omega
    refine ⟨hMin0, hMax0, ?_, h_lo, h_hi⟩
    rw [rawHInterval_some_iff]
    refine ⟨hbw0, hpar0, ?_, h0_min, by omega⟩
    unfold rawPhaseInterval
    dsimp only [HState.init]
    have hrem_ne : decide (remAtoms L b [] = 0) = false := decide_eq_false (by omega)
    have hok0 : (decide (0 ≤ hMax0) && decide (hMin0 ≤ hMax0)) = true := by
      simp [show 0 ≤ hMax0 by omega, show hMin0 ≤ hMax0 by omega]
    simp [hrem_ne, hok0, hMax0, hMin0, uRem0, lRem0]
  -- 2. Body + END -> Done or Body
  next hp =>
    cases hst : s.stack.tail with
    | nil =>
      have hfin : finishedH (some b) s = true := by simpa [hst] using hal
      obtain ⟨hcnt, hsum⟩ := (finishedH_some_iff b s).1 hfin
      have hbw : budgetWithin V L b s.elements = true := by
        unfold budgetWithin; rw [List.all_eq_true]; intro e _; simp [hcnt e]
      have hpar : parityOK L b s = true := by
        unfold parityOK
        cases L.parity with
        | none => rfl
        | some p =>
          have hp_ne : (s.phase == .start) = false := by simp [hp]
          simp [hp_ne, remWeightedNat_eq_zero_of_all_eq p hcnt, hsum]
      have hrem0 : remAtoms L b s.elements = 0 := remAtoms_eq_zero_of_all_eq hcnt
      have hu0 : remWeightedInt L b s.elements L.u = 0 :=
        remWeightedInt_eq_zero_of_remAtoms_zero L.u hrem0
      have hl0 : remWeightedInt L b s.elements L.lTree = 0 :=
        remWeightedInt_eq_zero_of_remAtoms_zero L.lTree hrem0
      have hopen_le : s.openFree ≤ s.free.sum := sumOpen_le_sum _ _
      by_cases hof0 : (s.openFree : Int) = 0
      · refine ⟨(b.hydrogens : Int), (b.hydrogens : Int), ?_, Int.le_refl _, Int.le_refl _⟩
        rw [rawHInterval_some_iff]
        refine ⟨hbw, hpar, ?_, by omega, Int.le_refl _⟩
        unfold rawPhaseInterval bodyInterval
        simp [hp, hrem0, hof0, hsum]
      · let fCur : Int := s.free.sum
        let fOpen : Int := s.openFree
        let fFrozen : Int := fCur - fOpen
        let hMin0 : Int := if hybrid then maxInt 0 (fFrozen - fOpen - 0)
          else maxInt 0 (maxInt (fCur + 0) (fFrozen + maxInt 0 (fOpen - 0)))
        have hlo_le : hMin0 ≤ (b.hydrogens : Int) := by
          dsimp [hMin0, fFrozen, fCur, fOpen]
          split
          · unfold maxInt; split <;> omega
          · unfold maxInt; repeat (first | split | omega)
        have h0_min : 0 ≤ hMin0 := by
          dsimp [hMin0]; split <;> exact maxInt_nonneg_left _
        refine ⟨hMin0, (b.hydrogens : Int), ?_, hlo_le, Int.le_refl _⟩
        rw [rawHInterval_some_iff]
        refine ⟨hbw, hpar, ?_, h0_min, hlo_le⟩
        unfold rawPhaseInterval
        simp only [hp, hrem0, hu0, hl0]
        rw [bodyInterval_some_iff]
        exact ⟨by omega, .inr ⟨by omega, by omega, rfl, by omega, hlo_le⟩⟩
    | cons g gs =>
      have hphase' : (applyH V Q s .end_).phase = .body := by
        simp [applyH, hp, popFrameH, hst]
      have hels' : (applyH V Q s .end_).elements = s.elements := by simp [applyH, hp, popFrameH]
      have hfree' : (applyH V Q s .end_).free = s.free := by simp [applyH, hp, popFrameH]
      have hbw : budgetWithin V L b s.elements = true := by rw [← hels']; exact hbw'
      have hpar : parityOK L b s = true := by
        unfold parityOK at hpar' ⊢
        have hp1 : ((applyH V Q s .end_).phase == .start) = false := by simp [hphase']
        have hp2 : (s.phase == .start) = false := by simp [hp]
        simpa [hp1, hp2, hels', hfree'] using hpar'
      obtain ⟨dropped, hdrop⟩ := sumOpen_clearRange_le s.free s.inOpen s.top.1 s.top.2
      have hopen_rel : s.openFree = (applyH V Q s .end_).openFree + dropped := by
        simpa [HState.openFree, applyH, hp, popFrameH] using hdrop
      have hopen_le : s.openFree ≤ s.free.sum := sumOpen_le_sum _ _
      unfold rawPhaseInterval at hrp'
      simp only [hphase', hels', hfree'] at hrp'
      rw [bodyInterval_some_iff] at hrp'
      let rem := remAtoms L b s.elements
      let uRem := remWeightedInt L b s.elements L.u
      let lRem := remWeightedInt L b s.elements L.lTree
      let fCur : Int := s.free.sum
      let fOpen : Int := s.openFree
      let fFrozen : Int := fCur - fOpen
      by_cases hz0 : rem = 0 ∧ fOpen = 0
      · have hz' : rem = 0 ∧ ((applyH V Q s .end_).openFree : Int) = 0 := by
          dsimp [rem, fOpen] at hz0; omega
        rcases hrp'.2 with ⟨_, _, _, rfl, rfl⟩ | ⟨hnot, _⟩
        · refine ⟨fCur, fCur, ?_, hlo', hhi'⟩
          rw [rawHInterval_some_iff]
          refine ⟨hbw, hpar, ?_, by dsimp [fCur]; omega, Int.le_refl _⟩
          unfold rawPhaseInterval bodyInterval
          dsimp [rem, fOpen, fCur] at hz0 ⊢
          simp [hp, hz0.1, hz0.2]
        · exact absurd hz' hnot
      · let hMax0 := fCur + uRem
        let hMin0 := if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
          else maxInt 0 (maxInt (fCur + lRem) (fFrozen + maxInt 0 (fOpen - 3 * (rem : Int))))
        have h0_min : 0 ≤ hMin0 := by dsimp [hMin0]; split <;> exact maxInt_nonneg_left _
        have h_hi : (b.hydrogens : Int) ≤ hMax0 := by
          rcases hrp'.2 with ⟨hr0, _, _, _, rfl⟩ | ⟨_, _, _, rfl, _⟩
          · have : uRem = 0 := remWeightedInt_eq_zero_of_remAtoms_zero L.u hr0
            dsimp [hMax0]; omega
          · dsimp [hMax0]; omega
        have h_lo : hMin0 ≤ (b.hydrogens : Int) := by
          rcases hrp'.2 with ⟨hr0, _, _, rfl, _⟩ | ⟨_, _, hlo_eq, _, _⟩
          · have hu0 : uRem = 0 := remWeightedInt_eq_zero_of_remAtoms_zero L.u hr0
            have hl0 : lRem = 0 := remWeightedInt_eq_zero_of_remAtoms_zero L.lTree hr0
            dsimp [hMin0, fFrozen, fCur, fOpen]
            rw [show rem = 0 from hr0, hu0]
            split
            · unfold maxInt; split <;> omega
            · rw [hl0]; unfold maxInt; repeat (first | split | omega)
          · subst hlo_eq
            dsimp [hMin0, fFrozen, fCur, fOpen]
            split
            · next hhyb =>
              simp only [hhyb, ↓reduceIte] at hlo'
              unfold maxInt at hlo' ⊢; repeat (first | split | omega)
            · next hnhyb =>
              simp only [hnhyb, Bool.false_eq_true, ↓reduceIte] at hlo'
              unfold maxInt at hlo' ⊢; repeat (first | split | omega)
        have hnot_dead : ¬(0 < rem ∧ fOpen ≤ 0) := by
          intro hd
          apply hrp'.1
          exact ⟨hd.1, by dsimp [fOpen] at hd; omega⟩
        refine ⟨hMin0, hMax0, ?_, h_lo, h_hi⟩
        rw [rawHInterval_some_iff]
        refine ⟨hbw, hpar, ?_, h0_min, by omega⟩
        unfold rawPhaseInterval
        simp only [hp]
        rw [bodyInterval_some_iff]
        exact ⟨hnot_dead, .inr ⟨hz0, by omega, rfl, rfl, by omega⟩⟩
  -- 3. Body + ATOM a -> AfterAtom a
  next a hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨ha, hfa⟩ := hal
    have hne : s.stack ≠ [] := by intro h; simp [HState.top, h] at ha
    have htop_mem : s.top ∈ s.stack := by
      cases hs : s.stack with | nil => contradiction | cons f rs => simp [HState.top, hs]
    have hopen_pos : 0 < s.openFree :=
      pos_of_nth_ge (Nat.le_refl 1) hfa (hi.top_open s.top htop_mem a ha)
    have hpar : parityOK L b s = true := by
      unfold parityOK at hpar' ⊢
      have hp1 : ((applyH V Q s (.atom a)).phase == .start) = false := by
        simp [applyH, hp, HState.setPhase]
      have hp2 : (s.phase == .start) = false := by simp [hp]
      simpa [applyH, hp, HState.setPhase, hp1, hp2] using hpar'
    have hbw : budgetWithin V L b s.elements = true := by
      simpa [applyH, hp, HState.setPhase] using hbw'
    have hs_set : applyH V Q s (.atom a) = s.setPhase (.afterAtom a) := by simp [applyH, hp]
    let rem := remAtoms L b s.elements
    let uRem := remWeightedInt L b s.elements L.u
    let lRem := remWeightedInt L b s.elements L.lTree
    let fCur : Int := s.free.sum
    let fOpen : Int := s.openFree
    let fFrozen : Int := fCur - fOpen
    let hMax1 := if decide (0 < rem) then fCur + uRem else fCur - 2 + uRem
    let hMin0 := if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
      else maxInt 0 (maxInt (fCur + lRem) (fFrozen + maxInt 0 (fOpen - 3 * (rem : Int))))
    have hrp_def : rawPhaseInterval V L hybrid b (s.setPhase (.afterAtom a)) =
        (if s.stack.isEmpty || !decide (a < s.top.2) then none
         else if !decide (0 < rem) && !(hybrid && canCloseFrom s (s.top.1 + a) 1) then none
         else if decide (0 ≤ hMax1) && decide (hMin0 ≤ hMax1) then some (hMin0, hMax1) else none) := rfl
    rw [hs_set, hrp_def] at hrp'
    have hst_empty : s.stack.isEmpty = false := isEmpty_eq_false_of_ne_nil hne
    simp only [hst_empty, decide_eq_true ha, Bool.not_true, Bool.false_or,
      Bool.false_eq_true, ↓reduceIte] at hrp'
    by_cases hca : (!decide (0 < rem) && !(hybrid && canCloseFrom s (s.top.1 + a) 1)) = true
    · rw [hca] at hrp'; simp at hrp'
    · have hca_f : (!decide (0 < rem) && !(hybrid && canCloseFrom s (s.top.1 + a) 1)) = false :=
        Bool.eq_false_iff.mpr hca
      rw [hca_f] at hrp'
      simp only [Bool.false_eq_true, ↓reduceIte] at hrp'
      by_cases hok1 : (decide (0 ≤ hMax1) && decide (hMin0 ≤ hMax1)) = true
      · rw [hok1] at hrp'
        simp only [↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hrp'
        rcases hrp' with ⟨rfl, rfl⟩
        let hMax0 := fCur + uRem
        have hhi_le : hMax1 ≤ hMax0 := by
          dsimp [hMax1, hMax0]; split <;> omega
        have h0_min : 0 ≤ hMin0 := by dsimp [hMin0]; split <;> exact maxInt_nonneg_left _
        have hlo_b : hMin0 ≤ (b.hydrogens : Int) := hlo'
        have hhi_b : (b.hydrogens : Int) ≤ hMax0 := Int.le_trans hhi' hhi_le
        have hle0 : hMin0 ≤ hMax0 := Int.le_trans hlo_b hhi_b
        refine ⟨hMin0, hMax0, ?_, hlo_b, hhi_b⟩
        rw [rawHInterval_some_iff]
        refine ⟨hbw, hpar, ?_, h0_min, hle0⟩
        unfold rawPhaseInterval
        simp only [hp]
        rw [bodyInterval_some_iff]
        exact ⟨by omega, .inr ⟨by omega, by dsimp [hMax0] at hle0; omega, rfl, rfl, hle0⟩⟩
      · rw [Bool.eq_false_iff.mpr hok1] at hrp'; simp at hrp'
  -- 4. AfterAtom a + BOND o -> AfterBond a o
  next a o hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨⟨ho1, ho3⟩, hfo⟩ := hal
    have hpa : s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ nth s.free (s.top.1 + a) := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    have hst_empty : s.stack.isEmpty = false := isEmpty_eq_false_of_ne_nil hpa.1
    have hbw : budgetWithin V L b s.elements = true := by
      simpa [applyH, hp, HState.setPhase] using hbw'
    have hpar : parityOK L b s = true := by
      unfold parityOK at hpar' ⊢
      have hp1 : ((applyH V Q s (.bond o)).phase == .start) = false := by
        simp [applyH, hp, HState.setPhase]
      have hp2 : (s.phase == .start) = false := by simp [hp]
      simpa [applyH, hp, HState.setPhase, hp1, hp2] using hpar'
    have hs_set : applyH V Q s (.bond o) = s.setPhase (.afterBond a o) := by simp [applyH, hp]
    let rem := remAtoms L b s.elements
    let uRem := remWeightedInt L b s.elements L.u
    let lRem := remWeightedInt L b s.elements L.lTree
    let fCur : Int := s.free.sum
    let fOpen : Int := s.openFree
    let fFrozen : Int := fCur - fOpen
    let oI : Int := o
    let hMax1 := if decide (0 < rem) then fCur - 2 * (oI - 1) + uRem else fCur - 2 * oI + uRem
    let hMin1 := if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
      else maxInt 0 (maxInt (fCur + lRem) (fFrozen + maxInt 0 (fOpen - oI - 3 * ((rem - 1 : Nat) : Int))))
    have hrp_def : rawPhaseInterval V L hybrid b (s.setPhase (.afterBond a o)) =
        (if s.stack.isEmpty || !decide (a < s.top.2) then none
         else if !decide (0 < rem) && !(hybrid && canCloseFrom s (s.top.1 + a) o) then none
         else if decide (0 ≤ hMax1) && decide (hMin1 ≤ hMax1) then some (hMin1, hMax1) else none) := rfl
    rw [hs_set, hrp_def] at hrp'
    simp only [hst_empty, decide_eq_true hpa.2.1, Bool.not_true, Bool.false_or,
      Bool.false_eq_true, ↓reduceIte] at hrp'
    by_cases hcb : (!decide (0 < rem) && !(hybrid && canCloseFrom s (s.top.1 + a) o)) = true
    · rw [hcb] at hrp'; simp at hrp'
    · have hcb_f : (!decide (0 < rem) && !(hybrid && canCloseFrom s (s.top.1 + a) o)) = false :=
        Bool.eq_false_iff.mpr hcb
      rw [hcb_f] at hrp'
      simp only [Bool.false_eq_true, ↓reduceIte] at hrp'
      have hca_ok : (!decide (0 < remAtoms L b s.elements) &&
          !(hybrid && canCloseFrom s (s.top.1 + a) 1)) = false := by
        cases hr : decide (0 < remAtoms L b s.elements) with
        | true => simp
        | false =>
          have hrf : decide (0 < rem) = false := hr
          cases hh : hybrid with
          | false => simp [hrf, hh] at hcb_f
          | true =>
            have hcco : canCloseFrom s (s.top.1 + a) o = true := by
              cases hc : canCloseFrom s (s.top.1 + a) o
              · simp [hrf, hh, hc] at hcb_f
              · rfl
            simp [canCloseFrom_mono ho1 hcco]
      by_cases hok1 : (decide (0 ≤ hMax1) && decide (hMin1 ≤ hMax1)) = true
      · rw [hok1] at hrp'
        simp only [↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hrp'
        rcases hrp' with ⟨rfl, rfl⟩
        let hMax0 := if decide (0 < rem) then fCur + uRem else fCur - 2 + uRem
        let hMin0 := if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
          else maxInt 0 (maxInt (fCur + lRem) (fFrozen + maxInt 0 (fOpen - 3 * (rem : Int))))
        have h_hi : hMax1 ≤ hMax0 := by
          dsimp [hMax1, hMax0, oI]; split <;> omega
        have h_lo : hMin0 ≤ hMin1 := by
          dsimp [hMin0, hMin1, oI]
          by_cases hhyb : hybrid = true
          · simp [hhyb]
          · have hhf : hybrid = false := Bool.eq_false_iff.mpr hhyb
            simp only [hhf, Bool.false_eq_true, ↓reduceIte]
            have hrem_pos : 0 < rem := by
              apply Classical.byContradiction; intro hnp
              have hrf : decide (0 < rem) = false := decide_eq_false hnp
              simp [hrf, hhf] at hcb_f
            unfold maxInt; repeat (first | split | omega)
        have h0_min : 0 ≤ hMin0 := by dsimp [hMin0]; split <;> exact maxInt_nonneg_left _
        have hlo_b : hMin0 ≤ (b.hydrogens : Int) := Int.le_trans h_lo hlo'
        have hhi_b : (b.hydrogens : Int) ≤ hMax0 := Int.le_trans hhi' h_hi
        refine ⟨hMin0, hMax0, ?_, hlo_b, hhi_b⟩
        rw [rawHInterval_some_iff]
        have hle0 : hMin0 ≤ hMax0 := Int.le_trans hlo_b hhi_b
        have h0_max : 0 ≤ hMax0 := Int.le_trans h0_min hle0
        refine ⟨hbw, hpar, ?_, h0_min, hle0⟩
        unfold rawPhaseInterval
        simp only [hp, hst_empty, hpa.2.1, decide_true, Bool.not_true, Bool.false_or,
          Bool.false_eq_true, ↓reduceIte, hca_ok]
        have hok0 : (decide (0 ≤ hMax0) && decide (hMin0 ≤ hMax0)) = true := by simp [h0_max, hle0]
        change (if (decide (0 ≤ hMax0) && decide (hMin0 ≤ hMax0)) = true then some (hMin0, hMax0) else none) =
          some (hMin0, hMax0)
        simp [hok0]
      · rw [Bool.eq_false_iff.mpr hok1] at hrp'; simp at hrp'
  -- 5. AfterBond a o + MOTIF m -> AfterMotif a o m
  next a o m hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨⟨hm, hentry⟩, hfit⟩ := hal
    obtain ⟨hne, ha, ho1, ho3, hfo⟩ :
        s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a) := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    have hmwf := hV m hm
    obtain ⟨b0, _, hfb0⟩ := (hasEntry_iff _ _).1 hentry
    have ho_le_fm : o ≤ (motifAt V m).free.sum := Nat.le_trans hfb0 (nth_le_sum _ _)
    have hfit_all : ∀ e, (motifAt V m).elements.count e + s.elements.count e ≤ b.count e :=
      (fits_some_iff b s.elements (motifAt V m) (hi.budget b rfl)).1 hfit
    have hrem_a := remAtoms_append hL.nodup hfit_all (hL.elems_in m hm)
    have hmpos : 0 < (motifAt V m).elements.length := hmwf.pos
    have hrem_pos : 0 < remAtoms L b s.elements := by omega
    have hub := hL.ub m hm
    have hlb := hL.lb m hm o ho1 ho3 hentry
    unfold motifSumInt at hub hlb
    have hst_empty : s.stack.isEmpty = false := isEmpty_eq_false_of_ne_nil hne
    have hbw : budgetWithin V L b s.elements = true := by
      simpa [applyH, hp, HState.setPhase] using hbw'
    have hpar : parityOK L b s = true := by
      unfold parityOK at hpar' ⊢
      have hp1 : ((applyH V Q s (.motif m)).phase == .start) = false := by
        simp [applyH, hp, HState.setPhase]
      have hp2 : (s.phase == .start) = false := by simp [hp]
      simpa [applyH, hp, HState.setPhase, hp1, hp2] using hpar'
    unfold rawPhaseInterval at hrp'
    have hs_set : applyH V Q s (.motif m) = s.setPhase (.afterMotif a o m) := by simp [applyH, hp]
    have hset_open : (s.setPhase (.afterMotif a o m)).openFree = s.openFree := rfl
    rw [hs_set] at hrp'
    simp only [hset_open] at hrp'
    simp only [HState.setPhase, hm, decide_true, hfit, Bool.not_true, Bool.false_or,
      Bool.false_eq_true, ↓reduceIte] at hrp'
    rw [bodyInterval_some_iff] at hrp'
    let rem := remAtoms L b s.elements
    let uRem := remWeightedInt L b s.elements L.u
    let lRem := remWeightedInt L b s.elements L.lTree
    let fCur : Int := s.free.sum
    let fOpen : Int := s.openFree
    let fFrozen : Int := fCur - fOpen
    let hMax0 := fCur - 2 * ((o : Int) - 1) + uRem
    let hMin0 := if hybrid then maxInt 0 (fFrozen - fOpen - uRem)
      else maxInt 0 (maxInt (fCur + lRem) (fFrozen + maxInt 0 (fOpen - (o : Int) - 3 * ((rem - 1 : Nat) : Int))))
    have h_hi : hi_b' ≤ hMax0 := by
      rcases hrp'.2 with ⟨hr_after, _, _, _, rfl⟩ | ⟨_, _, _, rfl, _⟩
      · have hrem_after0 : remAtoms L b (s.elements ++ (motifAt V m).elements) = 0 := by
          unfold Motif.size at hr_after; omega
        have hu_after0 := remWeightedInt_eq_zero_of_remAtoms_zero L.u hrem_after0
        have hu_eq := remWeightedInt_append hL.nodup L.u hfit_all (hL.elems_in m hm)
        dsimp [hMax0, uRem, fCur]; omega
      · dsimp [hMax0, uRem, fCur]; unfold motifSumInt; omega
    have h_lo : hMin0 ≤ lo' := by
      rcases hrp'.2 with ⟨hr_after, hopen_after0, _, rfl, _⟩ | ⟨_, _, hlo_eq, _, _⟩
      · have hrem_after0 : remAtoms L b (s.elements ++ (motifAt V m).elements) = 0 := by
          unfold Motif.size at hr_after; omega
        have hu_after0 := remWeightedInt_eq_zero_of_remAtoms_zero L.u hrem_after0
        have hu_eq := remWeightedInt_append hL.nodup L.u hfit_all (hL.elems_in m hm)
        have hl_after0 := remWeightedInt_eq_zero_of_remAtoms_zero L.lTree hrem_after0
        have hl_eq := remWeightedInt_append hL.nodup L.lTree hfit_all (hL.elems_in m hm)
        dsimp [hMin0, fFrozen, fCur, fOpen, uRem, lRem, rem]
        split
        · unfold maxInt; split <;> omega
        · unfold maxInt; repeat (first | split | omega)
      · subst hlo_eq
        dsimp [hMin0, fFrozen, fCur, fOpen, uRem, lRem, rem]
        by_cases hhyb : hybrid = true
        · simp only [hhyb, ↓reduceIte]
          unfold motifSumInt maxInt; repeat (first | split | omega)
        · have hhf : hybrid = false := Bool.eq_false_iff.mpr hhyb
          simp only [hhf, Bool.false_eq_true, ↓reduceIte]
          have hsz_pos : 1 ≤ (motifAt V m).size := hmwf.pos
          unfold motifSumInt maxInt; repeat (first | split | omega)
    have h0_min : 0 ≤ hMin0 := by dsimp [hMin0]; split <;> exact maxInt_nonneg_left _
    have hlo_b : hMin0 ≤ (b.hydrogens : Int) := Int.le_trans h_lo hlo'
    have hhi_b : (b.hydrogens : Int) ≤ hMax0 := Int.le_trans hhi' h_hi
    have hle0 : hMin0 ≤ hMax0 := Int.le_trans hlo_b hhi_b
    have h0_max : 0 ≤ hMax0 := Int.le_trans h0_min hle0
    refine ⟨hMin0, hMax0, ?_, hlo_b, hhi_b⟩
    rw [rawHInterval_some_iff]
    refine ⟨hbw, hpar, ?_, h0_min, hle0⟩
    unfold rawPhaseInterval
    have hrem_dec : decide (0 < remAtoms L b s.elements) = true := decide_eq_true hrem_pos
    simp only [hp, hst_empty, ha, decide_true, Bool.not_true, Bool.false_or,
      Bool.false_eq_true, ↓reduceIte, hrem_dec, Bool.false_and]
    have hok0 : (decide (0 ≤ hMax0) && decide (hMin0 ≤ hMax0)) = true := by simp [h0_max, hle0]
    change (if (decide (0 ≤ hMax0) && decide (hMin0 ≤ hMax0)) = true then some (hMin0, hMax0) else none) =
      some (hMin0, hMax0)
    simp [hok0]
  -- 6. AfterBond a o + CLOSE back -> Body (hybrid = true)
  next a o back hp =>
    dsimp only [] at hal
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hal
    obtain ⟨⟨⟨hhyb, ha⟩, hback⟩, ⟨⟨hne_sd, hfsrc⟩, hfdst⟩, hnb⟩ := hal
    obtain ⟨hne, _, ho1, ho3, _⟩ :
        s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a) := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    have htop_mem : s.top ∈ s.stack := by
      cases hs : s.stack with | nil => contradiction | cons f rs => simp [HState.top, hs]
    have hsrc_open : nthBool s.inOpen (s.top.1 + a) = true := hi.top_open s.top htop_mem a ha
    let src := s.top.1 + a
    let dst := s.natoms - 1 - back
    have ⟨hcc_o, _⟩ := canCloseFrom_of_witness ho1 hback hne_sd hfsrc hfdst hnb
    have e_sub1 : o ≤ nth s.free src := hfsrc
    have e_sub2 : o ≤ nth (subAt s.free src o) dst := by
      rw [nth_subAt_ne _ _ hne_sd.symm]; exact hfdst
    have hsum_free' : (closeRingH s a o back).free.sum + 2 * o = s.free.sum := by
      simp only [closeRingH]
      have s1 := sum_subAt e_sub1
      have s2 := sum_subAt e_sub2
      dsimp only [src, dst] at s1 s2
      omega
    have hopen_case : ((nthBool s.inOpen dst = true ∧
          (closeRingH s a o back).openFree + 2 * o = s.openFree) ∨
        (nthBool s.inOpen dst = false ∧
          (closeRingH s a o back).openFree + o = s.openFree)) := by
      simp only [HState.openFree, closeRingH]
      have o1 := sumOpen_subAt_true e_sub1 hsrc_open
      cases hdo : nthBool s.inOpen dst with
      | true =>
        have o2 := sumOpen_subAt_true e_sub2 hdo
        dsimp only [src, dst] at o1 o2
        exact .inl ⟨rfl, by omega⟩
      | false =>
        have o2 := sumOpen_subAt_false (fs := subAt s.free src o) (o := o) hdo
        dsimp only [src, dst] at o1 o2
        exact .inr ⟨rfl, by omega⟩
    have hels' : (applyH V Q s (.close back)).elements = s.elements := by
      simp [applyH, hp, closeRingH]
    have hbw : budgetWithin V L b s.elements = true := by rw [← hels']; exact hbw'
    have hpar : parityOK L b s = true := by
      unfold parityOK at hpar' ⊢
      cases hlp : L.parity with
      | none => rfl
      | some p =>
        have hp1 : ((applyH V Q s (.close back)).phase == .start) = false := by
          simp [applyH, hp, closeRingH]
        have hp2 : (s.phase == .start) = false := by simp [hp]
        have hfr_eq : (applyH V Q s (.close back)).free.sum = (closeRingH s a o back).free.sum := by
          simp [applyH, hp]
        rw [hlp, hp1, hels', hfr_eq] at hpar'
        rw [hp2]
        simp only [Bool.false_eq_true, ↓reduceIte] at hpar' ⊢
        rw [beq_iff_eq] at hpar' ⊢
        omega
    unfold rawPhaseInterval at hrp'
    have hp_body : (applyH V Q s (.close back)).phase = .body := by simp [applyH, hp, closeRingH]
    have hfr_eq : (applyH V Q s (.close back)).free = (closeRingH s a o back).free := by
      simp [applyH, hp]
    have hop_eq : (applyH V Q s (.close back)).openFree = (closeRingH s a o back).openFree := by
      simp [applyH, hp]
    simp only [hp_body, hels', hfr_eq, hop_eq, hhyb] at hrp'
    rw [bodyInterval_some_iff] at hrp'
    let rem := remAtoms L b s.elements
    let uRem := remWeightedInt L b s.elements L.u
    let fCur : Int := s.free.sum
    let fOpen : Int := s.openFree
    let fFrozen : Int := fCur - fOpen
    let hMax0 := if decide (0 < rem) then fCur - 2 * ((o : Int) - 1) + uRem else fCur - 2 * (o : Int) + uRem
    let hMin0 := maxInt 0 (fFrozen - fOpen - uRem)
    have hopen'_le : (closeRingH s a o back).openFree ≤ (closeRingH s a o back).free.sum :=
      sumOpen_le_sum _ _
    have h_hi : hi_b' ≤ hMax0 := by
      rcases hrp'.2 with ⟨hr0, _, _, _, rfl⟩ | ⟨_, _, _, rfl, _⟩
      · have hu0 : uRem = 0 := remWeightedInt_eq_zero_of_remAtoms_zero L.u hr0
        dsimp [hMax0, fCur, uRem]; split <;> omega
      · dsimp [hMax0, fCur, uRem]; split <;> omega
    have h_lo : hMin0 ≤ lo' := by
      rcases hrp'.2 with ⟨hr0, hfo0', _, rfl, _⟩ | ⟨_, _, hlo_eq, _, _⟩
      · have hu0 : uRem = 0 := remWeightedInt_eq_zero_of_remAtoms_zero L.u hr0
        dsimp [hMin0, fFrozen, fCur, fOpen, uRem]
        rcases hopen_case with ⟨_, ho_eq⟩ | ⟨_, ho_eq⟩ <;> (unfold maxInt; split <;> omega)
      · subst hlo_eq
        simp only [↓reduceIte]
        dsimp [hMin0, fFrozen, fCur, fOpen, uRem]
        rcases hopen_case with ⟨_, ho_eq⟩ | ⟨_, ho_eq⟩ <;>
          (unfold maxInt; repeat (first | split | omega))
    have h0_min : 0 ≤ hMin0 := maxInt_nonneg_left _
    have hlo_b : hMin0 ≤ (b.hydrogens : Int) := Int.le_trans h_lo hlo'
    have hhi_b : (b.hydrogens : Int) ≤ hMax0 := Int.le_trans hhi' h_hi
    have hle0 : hMin0 ≤ hMax0 := Int.le_trans hlo_b hhi_b
    have h0_max : 0 ≤ hMax0 := Int.le_trans h0_min hle0
    have hst_empty : s.stack.isEmpty = false := isEmpty_eq_false_of_ne_nil hne
    refine ⟨hMin0, hMax0, ?_, hlo_b, hhi_b⟩
    rw [rawHInterval_some_iff]
    refine ⟨hbw, hpar, ?_, h0_min, hle0⟩
    unfold rawPhaseInterval
    have hcc_src : canCloseFrom s (s.top.1 + a) o = true := hcc_o
    simp only [hp, hst_empty, ha, decide_true, Bool.not_true, Bool.false_or,
      Bool.false_eq_true, ↓reduceIte, hhyb, hcc_src, Bool.true_and, Bool.and_false]
    have hok0 : (decide (0 ≤ hMax0) && decide (hMin0 ≤ hMax0)) = true := by simp [h0_max, hle0]
    change (if (decide (0 ≤ hMax0) && decide (hMin0 ≤ hMax0)) = true then some (hMin0, hMax0) else none) =
      some (hMin0, hMax0)
    simp [hok0]
  -- 7. AfterMotif a o m + ATOM b -> Body
  next a o m b0 hp =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    obtain ⟨hb0, hfb0⟩ := hal
    obtain ⟨hne, ha, ho1, ho3, hfo, hm, hfit, _⟩ :
        s.stack ≠ [] ∧ a < s.top.2 ∧ 1 ≤ o ∧ o ≤ 3 ∧ o ≤ nth s.free (s.top.1 + a) ∧
        m < V.size ∧ fits (some b) s.elements (motifAt V m) = true ∧
        ∃ b1, b1 < (motifAt V m).size ∧ o ≤ nth (motifAt V m).free b1 := by
      have := hi.phase; simpa [HPhaseInv, hp] using this
    have hmwf := hV m hm
    have htop_mem : s.top ∈ s.stack := by
      cases hs : s.stack with | nil => contradiction | cons f rs => simp [HState.top, hs]
    have hsrc_lt : s.top.1 + a < s.free.length := by
      rw [hi.free_len]; have := hi.frames s.top htop_mem; omega
    have hsrc_open : nthBool s.inOpen (s.top.1 + a) = true := hi.top_open s.top htop_mem a ha
    have hne_sd : s.top.1 + a ≠ s.natoms + b0 := by have := hi.free_len; omega
    have e1 : o ≤ nth (s.free ++ (motifAt V m).free) (s.top.1 + a) := by
      rw [nth_append_left hsrc_lt]; exact hfo
    have e2 : o ≤ nth (subAt (s.free ++ (motifAt V m).free) (s.top.1 + a) o) (s.natoms + b0) := by
      rw [nth_subAt_ne _ _ hne_sd, ← hi.free_len, nth_append_right]; exact hfb0
    have hsum_att : (attachH V Q s a o m b0).free.sum + 2 * o = s.free.sum + (motifAt V m).free.sum := by
      simp only [attachH]
      have s1 := sum_subAt e1
      have s2 := sum_subAt e2
      rw [List.sum_append] at s1
      omega
    have hsrc_open_app : nthBool (s.inOpen ++ List.replicate (motifAt V m).size true) (s.top.1 + a) = true := by
      have hlt_open : s.top.1 + a < s.inOpen.length := by rw [hi.open_len, ← hi.free_len]; exact hsrc_lt
      rw [nthBool_append_left hlt_open]; exact hsrc_open
    have hdst_open_app : nthBool (s.inOpen ++ List.replicate (motifAt V m).size true) (s.natoms + b0) = true := by
      have h_eq : s.natoms + b0 = s.inOpen.length + b0 := by rw [hi.open_len]
      rw [h_eq, nthBool_append_right]; exact nthBool_replicate_true hb0
    have hopen_att : (attachH V Q s a o m b0).openFree + 2 * o = s.openFree + (motifAt V m).free.sum := by
      simp only [HState.openFree, attachH]
      have o1 := sumOpen_subAt_true e1 hsrc_open_app
      have o2 := sumOpen_subAt_true e2 hdst_open_app
      have happ := sumOpen_append (f2 := (motifAt V m).free) (b2 := List.replicate (motifAt V m).size true)
        (by rw [hi.free_len, hi.open_len])
      have hm_rep : sumOpen (motifAt V m).free (List.replicate (motifAt V m).size true) = (motifAt V m).free.sum := by
        rw [hmwf.free_len.symm]; exact sumOpen_replicate_true _
      omega
    have hfit_all : ∀ e, (motifAt V m).elements.count e + s.elements.count e ≤ b.count e :=
      (fits_some_iff b s.elements (motifAt V m) (hi.budget b rfl)).1 hfit
    have hbw : budgetWithin V L b s.elements = true :=
      budgetWithin_of_after hm rfl hL (hi.budget b rfl) (by simpa [applyH, hp, attachH] using hbw')
    have hpar : parityOK L b s = true := by
      unfold parityOK at hpar' ⊢
      cases hlp : L.parity with
      | none => rfl
      | some p =>
        have hp1 : ((applyH V Q s (.atom b0)).phase == .start) = false := by
          simp [applyH, hp, attachH]
        have hp2 : (s.phase == .start) = false := by simp [hp]
        have hels_a : (applyH V Q s (.atom b0)).elements = s.elements ++ (motifAt V m).elements := by
          simp [applyH, hp, attachH]
        have hfr_a : (applyH V Q s (.atom b0)).free.sum = (attachH V Q s a o m b0).free.sum := by
          simp [applyH, hp]
        rw [hlp, hp1, hels_a, hfr_a] at hpar'
        rw [hp2]
        simp only [Bool.false_eq_true, ↓reduceIte] at hpar' ⊢
        rw [beq_iff_eq] at hpar' ⊢
        have hrem_p := remWeightedNat_append hL.nodup p hfit_all (hL.elems_in m hm)
        have hmpar := hL.par p hlp m hm
        unfold motifSumNat at hmpar
        omega
    have hrem_a := remAtoms_append hL.nodup hfit_all (hL.elems_in m hm)
    have hrem_u := remWeightedInt_append hL.nodup L.u hfit_all (hL.elems_in m hm)
    have hrem_l := remWeightedInt_append hL.nodup L.lTree hfit_all (hL.elems_in m hm)
    refine ⟨lo', hi_b', ?_, hlo', hhi'⟩
    rw [rawHInterval_some_iff]
    refine ⟨hbw, hpar, ?_, h0_lo', hle_lh'⟩
    unfold rawPhaseInterval at hrp' ⊢
    have hp_att : (applyH V Q s (.atom b0)).phase = .body := by simp [applyH, hp, attachH]
    have hels_att : (applyH V Q s (.atom b0)).elements = s.elements ++ (motifAt V m).elements := by
      simp [applyH, hp, attachH]
    have hfr_att : (applyH V Q s (.atom b0)).free = (attachH V Q s a o m b0).free := by
      simp [applyH, hp]
    have hop_att : (applyH V Q s (.atom b0)).openFree = (attachH V Q s a o m b0).openFree := by
      simp [applyH, hp]
    simp only [hp_att, hels_att, hfr_att, hop_att] at hrp'
    simp only [hp, hm, decide_true, hfit, Bool.not_true, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
    have heq_rem : remAtoms L b s.elements - (motifAt V m).size =
        remAtoms L b (s.elements ++ (motifAt V m).elements) := by
      unfold Motif.size; omega
    have heq_fcur : (s.free.sum : Int) + (((motifAt V m).free.sum : Int) - 2 * (o : Int)) =
        ((attachH V Q s a o m b0).free.sum : Int) := by omega
    have heq_fopen : (s.openFree : Int) + (((motifAt V m).free.sum : Int) - 2 * (o : Int)) =
        ((attachH V Q s a o m b0).openFree : Int) := by omega
    have heq_ffroz : (s.free.sum : Int) - (s.openFree : Int) =
        ((attachH V Q s a o m b0).free.sum : Int) - ((attachH V Q s a o m b0).openFree : Int) := by
      omega
    have heq_urem : remWeightedInt L b s.elements L.u - motifSumInt (motifAt V m) L.u =
        remWeightedInt L b (s.elements ++ (motifAt V m).elements) L.u := by
      unfold motifSumInt; omega
    have heq_lrem : remWeightedInt L b s.elements L.lTree - motifSumInt (motifAt V m) L.lTree =
        remWeightedInt L b (s.elements ++ (motifAt V m).elements) L.lTree := by
      unfold motifSumInt; omega
    rw [heq_rem, heq_fcur, heq_fopen, heq_ffroz, heq_urem, heq_lrem]
    exact hrp'
  next => exact absurd hal (by simp)

/-! ### Main Soundness and Completeness Theorems -/

/-- **Headline Theorem 1 (`completable_lookaheadOK`)**:
If `s` satisfies the machine invariant `HInv` and can be completed by *any* sequence
`tail` in the unpruned grammar `runBase` to a finished target molecule `sDone` of
formula `b`, then `lookaheadOK V L hybrid b s = true` (the RDBE & hydrogen-interval
lookahead rules never declare `s` dead). -/
theorem completable_lookaheadOK {V : Vocab} {Q : ChargeTable} {L : LookaheadBounds}
    {hybrid : Bool} {b : Budget} {s sDone : HState} {tail : List HToken}
    (hV : VocabWF V) (hL : BoundsWF V L)
    (hi : HInv V Q (some b) s)
    (hRun : runBase V Q hybrid (some b) s tail = some sDone)
    (hDone : sDone.phase = .done) :
    lookaheadOK V L hybrid b s = true := by
  induction tail generalizing s with
  | nil =>
    simp only [runBase, Option.some.injEq] at hRun
    subst hRun
    exact lookaheadOK_of_done hi hDone
  | cons t ts ih =>
    simp only [runBase, stepBase] at hRun
    by_cases hal : allowedBase V hybrid (some b) s t = true
    · simp only [hal, ↓reduceIte] at hRun
      have hs' := ih (hi.step hV hal) hRun
      exact lookaheadOK_step_backward hV hL hi hal hs'
    · simp [hal] at hRun

/-- **Headline Theorem 2 (`stepLookahead_complete`)**:
Along any constructible completion `(t :: ts)` from `s` to a valid target molecule
`sDone` of formula `b`, the lookahead mask `allowedLookahead` accepts `t` (no valid
continuation step is ever pruned). -/
theorem stepLookahead_complete {V : Vocab} {Q : ChargeTable} {L : LookaheadBounds}
    {hybrid : Bool} {b : Budget} {s sDone : HState} {t : HToken} {ts : List HToken}
    (hV : VocabWF V) (hL : BoundsWF V L)
    (hi : HInv V Q (some b) s)
    (hRun : runBase V Q hybrid (some b) s (t :: ts) = some sDone)
    (hDone : sDone.phase = .done) :
    allowedLookahead V Q L hybrid (some b) s t = true := by
  have hs : lookaheadOK V L hybrid b s = true :=
    completable_lookaheadOK hV hL hi hRun hDone
  simp only [runBase, stepBase] at hRun
  by_cases hal : allowedBase V hybrid (some b) s t = true
  · simp only [hal, ↓reduceIte] at hRun
    have hs' : lookaheadOK V L hybrid b (applyH V Q s t) = true :=
      completable_lookaheadOK hV hL (hi.step hV hal) hRun hDone
    simp [allowedLookahead, hs, hal, hs']
  · simp [hal] at hRun

/-- Lookahead-pruned execution `runLookahead` is sound: every run accepted by
`runLookahead` is also a valid `runBase` execution producing the identical state. -/
theorem runLookahead_implies_runBase {V : Vocab} {Q : ChargeTable} {L : LookaheadBounds}
    {hybrid : Bool} {B : Option Budget} {s s' : HState} {ts : List HToken}
    (h : runLookahead V Q L hybrid B s ts = some s') :
    runBase V Q hybrid B s ts = some s' := by
  induction ts generalizing s with
  | nil => simpa [runLookahead, runBase] using h
  | cons t ts ih =>
    simp only [runLookahead, stepLookahead] at h
    by_cases hla : allowedLookahead V Q L hybrid B s t = true
    · simp only [hla, ↓reduceIte] at h
      have hbase : allowedBase V hybrid B s t = true := by
        cases B with
        | none => simpa [allowedLookahead] using hla
        | some b =>
          simp only [allowedLookahead, Bool.and_eq_true] at hla
          exact hla.1.2
      simp only [runBase, stepBase, hbase, ↓reduceIte]
      exact ih h
    · simp [hla] at h

/-- Lookahead-pruned execution `runLookahead` is complete: every constructible
continuation `ts` from `s` to a finished molecule `sDone` under `runBase` is
accepted untouched by `runLookahead`. -/
theorem runBase_done_implies_runLookahead {V : Vocab} {Q : ChargeTable} {L : LookaheadBounds}
    {hybrid : Bool} {b : Budget} {s sDone : HState} {ts : List HToken}
    (hV : VocabWF V) (hL : BoundsWF V L)
    (hi : HInv V Q (some b) s)
    (hRun : runBase V Q hybrid (some b) s ts = some sDone)
    (hDone : sDone.phase = .done) :
    runLookahead V Q L hybrid (some b) s ts = some sDone := by
  induction ts generalizing s with
  | nil => simpa [runBase, runLookahead] using hRun
  | cons t ts ih =>
    have hla := stepLookahead_complete hV hL hi hRun hDone
    simp only [runBase, stepBase] at hRun
    have hal : allowedBase V hybrid (some b) s t = true := by
      simp only [allowedLookahead, Bool.and_eq_true] at hla; exact hla.1.2
    simp only [hal, ↓reduceIte] at hRun
    simp only [runLookahead, stepLookahead, hla, ↓reduceIte]
    exact ih (hi.step hV hal) hRun

/-- **Headline Theorem 3 (`acceptedLookahead_iff_acceptedBase`)**:
Exact bi-directional equivalence between lookahead-pruned generation and unpruned
generation for any valid vocabulary `V` (`VocabWF`), sound bounds `L` (`BoundsWF`),
dipolar charge table `Q`, mode `hybrid : Bool` (pure-motif or hybrid motif + ring-closure),
and target formula `b : Budget`.

Lookahead pruning **never falsely prunes** any constructible target molecule, and never
admits an invalid molecule. -/
theorem acceptedLookahead_iff_acceptedBase {V : Vocab} {Q : ChargeTable} {L : LookaheadBounds}
    {hybrid : Bool} {b : Budget} {ts : List HToken} {s : HState}
    (hV : VocabWF V) (hL : BoundsWF V L) :
    AcceptedLookahead V Q L hybrid (some b) ts s ↔
      AcceptedBase V Q hybrid (some b) ts s := by
  constructor
  · rintro ⟨hRun, hDone⟩
    exact ⟨runLookahead_implies_runBase hRun, hDone⟩
  · rintro ⟨hRun, hDone⟩
    exact ⟨runBase_done_implies_runLookahead hV hL (HInv.init V Q (some b)) hRun hDone, hDone⟩

/-- Specialization of `acceptedLookahead_iff_acceptedBase` to `computeBounds V`,
requiring **only** `VocabWF V`. -/
theorem acceptedLookahead_computeBounds_iff {V : Vocab} {Q : ChargeTable}
    {hybrid : Bool} {b : Budget} {ts : List HToken} {s : HState}
    (hV : VocabWF V) :
    AcceptedLookahead V Q (computeBounds V) hybrid (some b) ts s ↔
      AcceptedBase V Q hybrid (some b) ts s :=
  acceptedLookahead_iff_acceptedBase hV (computedBounds_wf hV)

/-- Bridge to `Basic.lean`: on pure-motif token sequences (`hybrid = false`), `runBase`
tracks `MotifDecoder.run` element-for-element, free-valence-for-free-valence, and
bond-for-bond. -/
def State.matchesH (s0 : State) (s1 : HState) : Prop :=
  s1.elements = s0.elements ∧ s1.free = s0.free ∧ s1.bonds = s0.bonds ∧
    s1.stack = s0.stack ∧ s1.phase = s0.phase

theorem run_pure_implies_runBase {V : Vocab} {Q : ChargeTable} {B : Option Budget}
    {ts : List Token} {s0 s0' : State} {s1 : HState}
    (hm : s0.matchesH s1)
    (h : run V B s0 ts = some s0') :
    ∃ s1', runBase V Q false B s1 (ts.map HToken.ofPure) = some s1' ∧ s0'.matchesH s1' := by
  induction ts generalizing s0 s1 with
  | nil =>
    simp only [run, Option.some.injEq] at h; subst h
    exact ⟨s1, rfl, hm⟩
  | cons t ts ih =>
    simp only [run, step] at h
    by_cases hal0 : allowed V B s0 t = true
    · simp only [hal0, ↓reduceIte] at h
      obtain ⟨he, hf, hb, hst, hp⟩ := hm
      have hal1 : allowedBase V false B s1 (HToken.ofPure t) = true := by
        cases hsp : s0.phase <;> cases t <;>
          simp only [HToken.ofPure, allowed, allowedBase, HState.top, State.top, finished,
            finishedH, he, hf, hst, hp, hsp] at hal0 ⊢ <;>
          exact hal0
      have hm' : (apply V s0 t).matchesH (applyH V Q s1 (HToken.ofPure t)) := by
        cases hsp : s0.phase <;> cases t <;>
          simp only [HToken.ofPure, apply, applyH, startMotif, startMotifH, popFrame, popFrameH,
            attach, attachH, State.setPhase, HState.setPhase, State.natoms, HState.natoms,
            State.top, HState.top, State.matchesH, he, hf, hb, hst, hp, hsp] <;>
          (try split) <;> simp_all
      simp only [List.map_cons, runBase, stepBase, hal1, ↓reduceIte]
      exact ih hm' h
    · simp [hal0] at h

/-- **Headline Theorem 4 (`pure_accepted_implies_acceptedLookahead`)**:
Every sequence accepted by the original `MotifDecoder.AcceptedAs` (`Basic.lean`) for
target formula `b` is accepted by `AcceptedLookahead` with `hybrid = false`. -/
theorem pure_accepted_implies_acceptedLookahead {V : Vocab} {Q : ChargeTable}
    {L : LookaheadBounds} {b : Budget} {ts : List Token} {s0 : State}
    (hV : VocabWF V) (hL : BoundsWF V L)
    (hAcc : AcceptedAs V (some b) ts s0) :
    ∃ s1, AcceptedLookahead V Q L false (some b) (ts.map HToken.ofPure) s1 ∧ s0.matchesH s1 := by
  obtain ⟨hRun0, hDone0⟩ := hAcc
  have hm0 : State.init.matchesH HState.init := ⟨rfl, rfl, rfl, rfl, rfl⟩
  obtain ⟨s1, hRun1, hm1⟩ := run_pure_implies_runBase (Q := Q) hm0 hRun0
  have hBase : AcceptedBase V Q false (some b) (ts.map HToken.ofPure) s1 :=
    ⟨hRun1, hm1.2.2.2.2.trans hDone0⟩
  exact ⟨s1, (acceptedLookahead_iff_acceptedBase hV hL).2 hBase, hm1⟩

end MotifDecoder
