import MotifDecoder.Basic
import MotifDecoder.Accounting
/-!
Formal Verification of Multi-Fingerprint Conditioning (Excluding PubChem),
Signed ON/OFF Slot Quantization & Empty-Mask Guard, Per-Step Dynamic State
Invariants, and Murcko-Scaffold-Disjoint K-Fold OOF Soundness.

Every theorem in this module is proved constructively with zero `sorry`,
zero custom axioms, and zero `native_decide`.
-/
namespace MotifDecoder

/-! ## 1. PubChem-Free 7-Family Multi-Fingerprint Bit Space (`12,858` bits) -/

/-- Total bit width of the 7-family non-PubChem conditioning vector. -/
def multiFpBits : Nat := 12858

/-- Enumeration of the 7 permitted RDKit fingerprint families.
    PubChem (`881` bits) is intentionally excluded from the type universe. -/
inductive FpFamily where
  | ecfp4
  | ecfp6
  | fcfp4
  | rdkitPath
  | atomPair
  | topTorsion
  | maccs
  deriving DecidableEq, Repr

/-- Inclusive start bit of each non-PubChem family in `[0, 12858)`. -/
def familyStart : FpFamily → Nat
  | .ecfp4 => 0
  | .ecfp6 => 4096
  | .fcfp4 => 7374
  | .rdkitPath => 8166
  | .atomPair => 10214
  | .topTorsion => 11892
  | .maccs => 12719

/-- Exclusive end bit of each non-PubChem family in `[0, 12858)`
    (matches `MULTI_FINGERPRINT_FAMILY_ENDS` in `completion_fingerprint.rs`). -/
def familyEnd : FpFamily → Nat
  | .ecfp4 => 4096
  | .ecfp6 => 7374
  | .fcfp4 => 8166
  | .rdkitPath => 10214
  | .atomPair => 11892
  | .topTorsion => 12719
  | .maccs => 12858

/-- Map a global bit index `b` to its non-PubChem family (`none` when `b ≥ 12858`). -/
def familyOfBit (b : Nat) : Option FpFamily :=
  if b < 4096 then some .ecfp4
  else if b < 7374 then some .ecfp6
  else if b < 8166 then some .fcfp4
  else if b < 10214 then some .rdkitPath
  else if b < 11892 then some .atomPair
  else if b < 12719 then some .topTorsion
  else if b < 12858 then some .maccs
  else none

/-- Every family occupies a strictly non-empty sub-interval of `[0, 12858)`. -/
theorem familyRange_nonempty (f : FpFamily) :
    familyStart f < familyEnd f ∧ familyEnd f ≤ multiFpBits := by
  cases f <;> simp [familyStart, familyEnd, multiFpBits]

/-- Distinct fingerprint families occupy pairwise-disjoint bit ranges. -/
theorem familyRanges_disjoint {f₁ f₂ : FpFamily} {b : Nat}
    (hne : f₁ ≠ f₂)
    (h₁ : familyStart f₁ ≤ b ∧ b < familyEnd f₁)
    (h₂ : familyStart f₂ ≤ b ∧ b < familyEnd f₂) : False := by
  cases f₁ <;> cases f₂ <;> simp only [familyStart, familyEnd] at h₁ h₂
  all_goals first | exact hne rfl | omega

/-- Exact characterization: `familyOfBit b = some f` iff `b` lies in `f`'s half-open range. -/
theorem familyOfBit_eq_some_iff (b : Nat) (f : FpFamily) :
    familyOfBit b = some f ↔ familyStart f ≤ b ∧ b < familyEnd f := by
  unfold familyOfBit
  by_cases h0 : b < 4096
  · simp only [h0, ↓reduceIte]
    cases f <;> simp [familyStart, familyEnd] <;> omega
  · by_cases h1 : b < 7374
    · simp only [h0, h1, ↓reduceIte]
      cases f <;> simp [familyStart, familyEnd] <;> omega
    · by_cases h2 : b < 8166
      · simp only [h0, h1, h2, ↓reduceIte]
        cases f <;> simp [familyStart, familyEnd] <;> omega
      · by_cases h3 : b < 10214
        · simp only [h0, h1, h2, h3, ↓reduceIte]
          cases f <;> simp [familyStart, familyEnd] <;> omega
        · by_cases h4 : b < 11892
          · simp only [h0, h1, h2, h3, h4, ↓reduceIte]
            cases f <;> simp [familyStart, familyEnd] <;> omega
          · by_cases h5 : b < 12719
            · simp only [h0, h1, h2, h3, h4, h5, ↓reduceIte]
              cases f <;> simp [familyStart, familyEnd] <;> omega
            · by_cases h6 : b < 12858
              · simp only [h0, h1, h2, h3, h4, h5, h6, ↓reduceIte]
                cases f <;> simp [familyStart, familyEnd] <;> omega
              · simp only [h0, h1, h2, h3, h4, h5, h6, ↓reduceIte]
                cases f <;> simp [familyStart, familyEnd] <;> omega

/-- Completeness of the 7-family partition: every bit `b < 12858` maps to a valid family. -/
theorem familyOfBit_complete {b : Nat} (hb : b < multiFpBits) :
    ∃ f : FpFamily, familyOfBit b = some f ∧ familyStart f ≤ b ∧ b < familyEnd f := by
  unfold multiFpBits at hb
  by_cases h0 : b < 4096
  · refine ⟨.ecfp4, (familyOfBit_eq_some_iff b .ecfp4).2 ?_, ?_⟩ <;> (simp [familyStart, familyEnd]; omega)
  · by_cases h1 : b < 7374
    · refine ⟨.ecfp6, (familyOfBit_eq_some_iff b .ecfp6).2 ?_, ?_⟩ <;> (simp [familyStart, familyEnd]; omega)
    · by_cases h2 : b < 8166
      · refine ⟨.fcfp4, (familyOfBit_eq_some_iff b .fcfp4).2 ?_, ?_⟩ <;> (simp [familyStart, familyEnd]; omega)
      · by_cases h3 : b < 10214
        · refine ⟨.rdkitPath, (familyOfBit_eq_some_iff b .rdkitPath).2 ?_, ?_⟩ <;> (simp [familyStart, familyEnd]; omega)
        · by_cases h4 : b < 11892
          · refine ⟨.atomPair, (familyOfBit_eq_some_iff b .atomPair).2 ?_, ?_⟩ <;> (simp [familyStart, familyEnd]; omega)
          · by_cases h5 : b < 12719
            · refine ⟨.topTorsion, (familyOfBit_eq_some_iff b .topTorsion).2 ?_, ?_⟩ <;> (simp [familyStart, familyEnd]; omega)
            · refine ⟨.maccs, (familyOfBit_eq_some_iff b .maccs).2 ?_, ?_⟩ <;> (simp [familyStart, familyEnd]; omega)

/-- Out-of-range bits (`b ≥ 12858`) are rejected with `none`. -/
theorem familyOfBit_out_of_range {b : Nat} (hb : multiFpBits ≤ b) :
    familyOfBit b = none := by
  unfold multiFpBits at hb
  unfold familyOfBit
  repeat (split <;> try omega)
  rfl

/-! ## 2. Signed ON/OFF Bucket Partition & Empty-Mask Attention Guard -/

/-- Number of rows in the signed fingerprint bucket table (`0` pad, `1..8` ON, `9..16` OFF). -/
def signedBucketRows : Nat := 17

def isPadBucket (k : Nat) : Prop := k = 0
def isPosBucket (k : Nat) : Prop := 1 ≤ k ∧ k ≤ 8
def isNegBucket (k : Nat) : Prop := 9 ≤ k ∧ k ≤ 16

/-- Every valid bucket ID `k < 17` falls into at least one of `{pad, posON, negOFF}`,
    and the three classes are pairwise disjoint (confident-OFF never collides with ON or pad). -/
theorem signedBucket_partition {k : Nat} (hk : k < signedBucketRows) :
    (isPadBucket k ∨ isPosBucket k ∨ isNegBucket k) ∧
    ¬(isPadBucket k ∧ isPosBucket k) ∧
    ¬(isPadBucket k ∧ isNegBucket k) ∧
    ¬(isPosBucket k ∧ isNegBucket k) := by
  unfold signedBucketRows isPadBucket isPosBucket isNegBucket at *
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

/-- Safe row-validity mask corresponding to `safe_attention_mask` in `completion_fingerprint.rs`:
    if every slot in a non-empty row is masked (`false`, as under `p_empty`), enable slot `0`
    solely for softmax normalization so `∑ exp` is strictly positive (`≥ 1` term, never `0/0`). -/
def safeMaskRow (v : List Bool) : List Bool :=
  if v.any id then v
  else match v with
    | [] => []
    | _ :: tail => true :: tail

theorem safeMaskRow_length (v : List Bool) : (safeMaskRow v).length = v.length := by
  unfold safeMaskRow
  split
  · rfl
  · cases v <;> rfl

/-- Any non-empty validity row produces at least one active softmax entry under `safeMaskRow`. -/
theorem safeMaskRow_has_valid {v : List Bool} (hne : 0 < v.length) :
    (safeMaskRow v).any id = true := by
  unfold safeMaskRow
  split
  · assumption
  · cases v with
    | nil => simp at hne
    | cons _ tail => simp

/-- Exact preservation on non-empty fingerprint rows: when at least one slot is valid,
    `safeMaskRow v = v` (zero perturbation to normal fingerprint attention). -/
theorem safeMaskRow_eq_of_any {v : List Bool} (hv : v.any id = true) :
    safeMaskRow v = v := by
  simp [safeMaskRow, hv]

/-! ## 3. Per-Step Dynamic State Invariants (Formula Residual & Unsatisfied FP) -/

/-- Remaining count of heavy element `e` relative to target `b`. -/
def remElem (b : Budget) (els : List Nat) (e : Nat) : Nat :=
  b.count e - els.count e

/-- Remaining element counts decrease monotonically whenever motif atoms `more` are appended. -/
theorem remElem_antitone_append (b : Budget) (els more : List Nat) (e : Nat) :
    remElem b (els ++ more) e ≤ remElem b els e := by
  simp only [remElem, List.count_append]
  omega

/-- Exact non-truncating subtraction of remaining element counts on every budget-legal push. -/
theorem remElem_exact_append {b : Budget} {els more : List Nat} {e : Nat}
    (hfit : els.count e + more.count e ≤ b.count e) :
    remElem b (els ++ more) e + more.count e = remElem b els e := by
  simp only [remElem, List.count_append]
  omega

/-- On any budget-legal state (`els.count e ≤ b.count e`), the remaining count reaches `0`
    if and only if the element's target count is matched exactly. -/
theorem remElem_eq_zero_iff {b : Budget} {els : List Nat} {e : Nat}
    (hle : els.count e ≤ b.count e) :
    remElem b els e = 0 ↔ els.count e = b.count e := by
  unfold remElem
  omega

/-- Update the satisfied-fingerprint predicate when pushing a motif whose active bitset is `mBits`. -/
def pushMotifBits (sat : Nat → Bool) (mBits : List Nat) (bit : Nat) : Bool :=
  sat bit || mBits.contains bit

/-- Monotonicity of `satisfied_fp`: once a fingerprint bit is satisfied by an placed motif,
    it remains satisfied across all subsequent steps (`S_t ⊆ S_{t+1}`). -/
theorem pushMotifBits_monotone (sat : Nat → Bool) (mBits : List Nat) (bit : Nat)
    (hs : sat bit = true) :
    pushMotifBits sat mBits bit = true := by
  simp [pushMotifBits, hs]

/-- A conditioning slot `(bit, isPos)` where `isPos = true` for ON (`1..8`) and `false` for OFF (`9..16`). -/
abbrev SignedSlot := Nat × Bool

/-- Count of positive (`ON`) slots not yet satisfied by `sat`. -/
def unsatPosCount : List SignedSlot → (Nat → Bool) → Nat
  | [], _ => 0
  | (bit, isPos) :: rest, sat =>
      (if isPos && !sat bit then 1 else 0) + unsatPosCount rest sat

/-- Total count of positive (`ON`) slots. -/
def totalPosCount : List SignedSlot → Nat
  | [] => 0
  | (_, isPos) :: rest => (if isPos then 1 else 0) + totalPosCount rest

/-- Count of confident-negative (`OFF`) slots violated so far (`sat bit = true`). -/
def negViolatedCount : List SignedSlot → (Nat → Bool) → Nat
  | [], _ => 0
  | (bit, isPos) :: rest, sat =>
      (if !isPos && sat bit then 1 else 0) + negViolatedCount rest sat

/-- `unsatPosCount` is bounded above by `totalPosCount` (`unsat_pos_frac ∈ [0, 1]`). -/
theorem unsatPosCount_le_totalPosCount (slots : List SignedSlot) (sat : Nat → Bool) :
    unsatPosCount slots sat ≤ totalPosCount slots := by
  induction slots with
  | nil => simp [unsatPosCount, totalPosCount]
  | cons hd tl ih =>
    rcases hd with ⟨bit, isPos⟩
    simp only [unsatPosCount, totalPosCount]
    cases isPos <;> cases sat bit <;> simp <;> omega

/-- Antitone invariant: `unsatPosCount` never increases when a new motif is pushed. -/
theorem unsatPosCount_antitone_push (slots : List SignedSlot) (sat : Nat → Bool) (mBits : List Nat) :
    unsatPosCount slots (pushMotifBits sat mBits) ≤ unsatPosCount slots sat := by
  induction slots with
  | nil => simp [unsatPosCount]
  | cons hd tl ih =>
    rcases hd with ⟨bit, isPos⟩
    have hhead :
        (if isPos && !(pushMotifBits sat mBits bit) then 1 else 0) ≤
        (if isPos && !sat bit then 1 else 0) := by
      unfold pushMotifBits
      cases isPos <;> cases (sat bit) <;> cases (mBits.contains bit) <;> simp
    simp only [unsatPosCount]
    omega

/-- Monotone violation flag: once a confident-OFF bit is violated (`sat bit = true`),
    `negViolatedCount` never decreases on later pushes. -/
theorem negViolatedCount_monotone_push (slots : List SignedSlot) (sat : Nat → Bool) (mBits : List Nat) :
    negViolatedCount slots sat ≤ negViolatedCount slots (pushMotifBits sat mBits) := by
  induction slots with
  | nil => simp [negViolatedCount]
  | cons hd tl ih =>
    rcases hd with ⟨bit, isPos⟩
    have hhead :
        (if !isPos && sat bit then 1 else 0) ≤
        (if !isPos && pushMotifBits sat mBits bit then 1 else 0) := by
      unfold pushMotifBits
      cases isPos <;> cases (sat bit) <;> cases (mBits.contains bit) <;> simp
    simp only [negViolatedCount]
    omega

/-! ## 4. Murcko-Scaffold-Disjoint K-Fold OOF & Holdout Soundness -/

section OOFDisjointness
variable {Mol Scaf : Type} {K : Nat}

/-- Molecule `m` is in the training split of fold `k`. -/
def inFoldTrain (scaf : Mol → Scaf) (isHoldout : Scaf → Bool) (foldOf : Scaf → Fin K)
    (k : Fin K) (m : Mol) : Prop :=
  isHoldout (scaf m) = false ∧ foldOf (scaf m) ≠ k

/-- Molecule `m` receives its out-of-fold (OOF) prediction from fold `k`. -/
def inFoldOOF (scaf : Mol → Scaf) (isHoldout : Scaf → Bool) (foldOf : Scaf → Fin K)
    (k : Fin K) (m : Mol) : Prop :=
  isHoldout (scaf m) = false ∧ foldOf (scaf m) = k

/-- Molecule `m` belongs to the held-out selection/test split. -/
def inHoldout (scaf : Mol → Scaf) (isHoldout : Scaf → Bool) (m : Mol) : Prop :=
  isHoldout (scaf m) = true

/-- Every non-holdout molecule is assigned to a unique OOF fold `k = foldOf (scaf m)`. -/
theorem oof_unique_fold (scaf : Mol → Scaf) (isHoldout : Scaf → Bool) (foldOf : Scaf → Fin K)
    {m : Mol} (hnh : isHoldout (scaf m) = false) :
    inFoldOOF scaf isHoldout foldOf (foldOf (scaf m)) m ∧
    ∀ k : Fin K, inFoldOOF scaf isHoldout foldOf k m → k = foldOf (scaf m) := by
  refine ⟨⟨hnh, rfl⟩, ?_⟩
  intro k hk
  exact hk.2.symm

/-- Own-label exclusion: no molecule evaluated in fold `k`'s OOF set is in fold `k`'s training set. -/
theorem oof_excludes_own_molecule (scaf : Mol → Scaf) (isHoldout : Scaf → Bool) (foldOf : Scaf → Fin K)
    {k : Fin K} {q : Mol}
    (hoof : inFoldOOF scaf isHoldout foldOf k q) :
    ¬ inFoldTrain scaf isHoldout foldOf k q := by
  intro htr
  exact htr.2 hoof.2

/-- Strict Murcko-scaffold disjointness of OOF predictions:
    no training molecule `m` of fold `k` shares a Murcko scaffold with any OOF query `q` of fold `k`. -/
theorem oof_scaffold_disjoint (scaf : Mol → Scaf) (isHoldout : Scaf → Bool) (foldOf : Scaf → Fin K)
    {k : Fin K} {m q : Mol}
    (htr : inFoldTrain scaf isHoldout foldOf k m)
    (hoof : inFoldOOF scaf isHoldout foldOf k q) :
    scaf m ≠ scaf q := by
  intro heq
  apply htr.2
  rw [heq]
  exact hoof.2

/-- Strict Murcko-scaffold disjointness of held-out evaluation:
    no molecule `m` in any fold's training or OOF set shares a Murcko scaffold with any held-out query `q`. -/
theorem holdout_scaffold_disjoint_all_folds
    (scaf : Mol → Scaf) (isHoldout : Scaf → Bool) (foldOf : Scaf → Fin K)
    {k : Fin K} {m q : Mol}
    (hm : inFoldTrain scaf isHoldout foldOf k m ∨ inFoldOOF scaf isHoldout foldOf k m)
    (hq : inHoldout scaf isHoldout q) :
    scaf m ≠ scaf q := by
  intro heq
  rcases hm with ⟨hfalse, _⟩ | ⟨hfalse, _⟩
  · rw [heq] at hfalse
    rw [inHoldout] at hq
    rw [hfalse] at hq
    cases hq
  · rw [heq] at hfalse
    rw [inHoldout] at hq
    rw [hfalse] at hq
    cases hq

end OOFDisjointness

end MotifDecoder
