import MotifDecoder.Basic
import MotifDecoder.DynamicState
/-!
Formal Verification of Full-Dataset Nested Murcko-Scaffold-Disjoint OOF Partitioning,
Early-Stopping Checkpoint Optimality, Jensen-Shannon Spectral Entropy Similarity,
Dual-Grid Precursor-Cut Neutral-Loss Indexing, and Advantage-Weighted Policy Improvement.

All theorems are proved constructively with zero `sorry`, zero custom axioms,
and zero `native_decide`.
-/
namespace MotifDecoder

/-! ## 1. Jensen-Shannon Spectral Entropy Similarity & Precursor-Cut Dual Grid -/

/-- Unnormalized Jensen-Shannon divergence numerator `2 * H_mix - H_p - H_q`
    scaled by integer precision, where `L4 > 0` represents `ln 4` in fixed-point units. -/
def jsdNumerator (hp hq hmix : Int) : Int :=
  2 * hmix - hp - hq

/-- Scaled Spectral Entropy Similarity `L4 - (2 * H_mix - H_p - H_q)`
    (equals `L4 * Sim_SE(p, q)` before dividing by `L4 > 0`). -/
def spectralEntropySimScaled (L4 hp hq hmix : Int) : Int :=
  L4 - jsdNumerator hp hq hmix

/-- **Symmetry of Spectral Entropy Similarity**:
    Whenever mixture entropy is symmetric (`hmix_pq = hmix_qp`),
    `Sim_SE(p, q) = Sim_SE(q, p)`. -/
theorem spectralEntropySim_symm
    (L4 hp hq hmix : Int) :
    spectralEntropySimScaled L4 hp hq hmix = spectralEntropySimScaled L4 hq hp hmix := by
  unfold spectralEntropySimScaled jsdNumerator
  omega

/-- **Exact Self-Similarity Identity (`Sim_SE(p, p) = 1`)**:
    When `q = p`, `hmix = hp = hq`, so `jsdNumerator hp hp hp = 0` and
    `spectralEntropySimScaled L4 hp hp hp = L4` (unit similarity `L4 / L4 = 1`). -/
theorem spectralEntropySim_self
    (L4 hp : Int) :
    jsdNumerator hp hp hp = 0 ∧ spectralEntropySimScaled L4 hp hp hp = L4 := by
  unfold spectralEntropySimScaled jsdNumerator
  omega

/-- **Exact `[0, 1]` Bounds of Spectral Entropy Similarity**:
    Under Jensen concavity of Shannon entropy (`hp + hq ≤ 2 * hmix`) and the
    binary mixture bound (`2 * hmix - hp - hq ≤ L4`), scaled Spectral Entropy
    Similarity lies strictly within `[0, L4]`. -/
theorem spectralEntropySim_bounds
    {L4 hp hq hmix : Int}
    (h_concave : hp + hq ≤ 2 * hmix)
    (h_upper : 2 * hmix - hp - hq ≤ L4) :
    0 ≤ spectralEntropySimScaled L4 hp hq hmix ∧
    spectralEntropySimScaled L4 hp hq hmix ≤ L4 := by
  unfold spectralEntropySimScaled jsdNumerator
  omega

/-- **Precursor-Cut Neutral-Loss Bin Soundness**:
    Given precursor bin `bPrec`, precursor exclusion cut `cut ≥ 1`, and neutral-loss
    bin offset `nl` satisfying `cut ≤ nl` and `nl < bPrec`, the mapped fragment m/z bin
    `bFrag = bPrec - nl` is strictly positive (`0 < bFrag`) and strictly respects the
    precursor exclusion cut (`bFrag ≤ bPrec - cut`). -/
theorem neutralLossBin_in_bounds
    {bPrec cut nl : Nat}
    (_hcut : 1 ≤ cut)
    (h_lo : cut ≤ nl)
    (h_hi : nl < bPrec) :
    0 < bPrec - nl ∧ bPrec - nl ≤ bPrec - cut := by
  omega

/-! ## 2. Monotone Expected Spectral Entropy Improvement via Advantage Reweighting -/

/-- Candidate rollout entry `(p0, R, w)` with baseline mass `p0`, spectral entropy
    reward `R`, and policy advantage weight `w = g(R)`. -/
structure RolloutEntry where
  p0 : Int
  reward : Int
  weight : Int
  deriving DecidableEq, Repr

/-- Baseline partition sum `Z0 = ∑ p0_i`. -/
def sumBase : List RolloutEntry → Int
  | [] => 0
  | e :: es => e.p0 + sumBase es

/-- Baseline unnormalized expected reward `E0 = ∑ p0_i * R_i`. -/
def sumBaseReward : List RolloutEntry → Int
  | [] => 0
  | e :: es => e.p0 * e.reward + sumBaseReward es

/-- Advantage-weighted partition sum `Z1 = ∑ p0_i * w_i`. -/
def sumWeighted : List RolloutEntry → Int
  | [] => 0
  | e :: es => e.p0 * e.weight + sumWeighted es

/-- Advantage-weighted unnormalized expected reward `E1 = ∑ p0_i * w_i * R_i`. -/
def sumWeightedReward : List RolloutEntry → Int
  | [] => 0
  | e :: es => e.p0 * e.weight * e.reward + sumWeightedReward es

/-- Order-comonotonicity predicate `(R_a - R_b) * (w_a - w_b) ≥ 0`, satisfied by every
    non-decreasing advantage mapping `w = g(R)` (such as `exp(β * R)` for `β > 0`). -/
def Comonotone (a b : RolloutEntry) : Prop :=
  0 ≤ (a.reward - b.reward) * (a.weight - b.weight)

/-- Cross-covariance helper between one head entry `a` and a tail list `es`:
    `a.p0 * (a.weight * a.reward * sumBase es + sumWeighted es * a.reward
             - a.weight * sumBaseReward es - sumWeightedReward es) ≥ 0` -/
private theorem cross_comonotone_nonneg
    (a : RolloutEntry) (es : List RolloutEntry)
    (ha : 0 ≤ a.p0)
    (hes_p : ∀ b ∈ es, 0 ≤ b.p0)
    (h_como : ∀ b ∈ es, Comonotone a b) :
    a.p0 * a.weight * sumBaseReward es + a.p0 * a.reward * sumWeighted es ≤
      a.p0 * a.weight * a.reward * sumBase es + a.p0 * sumWeightedReward es := by
  induction es with
  | nil =>
      simp [sumBase, sumBaseReward, sumWeighted, sumWeightedReward]
  | cons b tl ih =>
      have hb_p : 0 ≤ b.p0 := hes_p b (by simp)
      have h_ab : 0 ≤ (a.reward - b.reward) * (a.weight - b.weight) := h_como b (by simp)
      have htl_p : ∀ c ∈ tl, 0 ≤ c.p0 := fun c hc => hes_p c (by simp [hc])
      have htl_c : ∀ c ∈ tl, Comonotone a c := fun c hc => h_como c (by simp [hc])
      have h_ih := ih htl_p htl_c
      have h_pair_prod : 0 ≤ a.p0 * b.p0 * ((a.reward - b.reward) * (a.weight - b.weight)) := by
        have hp_ab : 0 ≤ a.p0 * b.p0 := Int.mul_nonneg ha hb_p
        exact Int.mul_nonneg hp_ab h_ab
      have h_alg :
          a.p0 * b.p0 * ((a.reward - b.reward) * (a.weight - b.weight)) =
          (a.p0 * a.weight * a.reward * b.p0 + a.p0 * (b.p0 * b.weight * b.reward)) -
          (a.p0 * a.weight * (b.p0 * b.reward) + a.p0 * a.reward * (b.p0 * b.weight)) := by
        have expand1 :
            (a.reward - b.reward) * (a.weight - b.weight) =
            a.reward * a.weight - a.reward * b.weight - b.reward * a.weight + b.reward * b.weight := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
          omega
        rw [expand1]
        rw [Int.mul_add, Int.mul_sub, Int.mul_sub]
        have t1 : a.p0 * b.p0 * (a.reward * a.weight) = a.p0 * a.weight * a.reward * b.p0 := by
          ac_rfl
        have t2 : a.p0 * b.p0 * (a.reward * b.weight) = a.p0 * a.reward * (b.p0 * b.weight) := by
          ac_rfl
        have t3 : a.p0 * b.p0 * (b.reward * a.weight) = a.p0 * a.weight * (b.p0 * b.reward) := by
          ac_rfl
        have t4 : a.p0 * b.p0 * (b.reward * b.weight) = a.p0 * (b.p0 * b.weight * b.reward) := by
          ac_rfl
        rw [t1, t2, t3, t4]
        omega
      simp only [sumBase, sumBaseReward, sumWeighted, sumWeightedReward]
      rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
      omega

/-- **Monotone Spectral-Entropy Policy Improvement (`E_{p*}[R] ≥ E_{p0}[R]`)**:
    For any rollout pool `es` with `p0 ≥ 0` and comonotone advantage weights `w = g(R)`,
    `(∑ p0_i) * (∑ p0_i * w_i * R_i) ≥ (∑ p0_i * w_i) * (∑ p0_i * R_i)`. -/
theorem advantageWeighted_improves_expected_reward
    (es : List RolloutEntry)
    (hp : ∀ e ∈ es, 0 ≤ e.p0)
    (h_como : ∀ a ∈ es, ∀ b ∈ es, Comonotone a b) :
    sumWeighted es * sumBaseReward es ≤ sumBase es * sumWeightedReward es := by
  induction es with
  | nil =>
      simp [sumBase, sumBaseReward, sumWeighted, sumWeightedReward]
  | cons a tl ih =>
      have ha : 0 ≤ a.p0 := hp a (by simp)
      have htl_p : ∀ e ∈ tl, 0 ≤ e.p0 := fun e he => hp e (by simp [he])
      have htl_como : ∀ x ∈ tl, ∀ y ∈ tl, Comonotone x y :=
        fun x hx y hy => h_como x (by simp [hx]) y (by simp [hy])
      have h_ih := ih htl_p htl_como
      have h_cross := cross_comonotone_nonneg a tl ha htl_p (fun b hb => h_como a (by simp) b (by simp [hb]))
      simp only [sumBase, sumBaseReward, sumWeighted, sumWeightedReward]
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.add_mul, Int.mul_add, Int.mul_add]
      have h_diag : (a.p0 * a.weight) * (a.p0 * a.reward) = a.p0 * (a.p0 * a.weight * a.reward) := by
        ac_rfl
      have h_l1 : (a.p0 * a.weight) * sumBaseReward tl = a.p0 * a.weight * sumBaseReward tl := by
        ac_rfl
      have h_l2 : sumWeighted tl * (a.p0 * a.reward) = a.p0 * a.reward * sumWeighted tl := by
        ac_rfl
      have h_r2 : sumBase tl * (a.p0 * a.weight * a.reward) = a.p0 * a.weight * a.reward * sumBase tl := by
        ac_rfl
      omega

/-- **Strict Spectral-Entropy Policy Improvement on Non-Degenerate Rollouts**:
    Whenever two sampled candidates have `p1 > 0, p2 > 0`, `R1 > R2`, and `w1 > w2`,
    advantage reweighting strictly increases expected Spectral Entropy Similarity. -/
theorem advantageWeighted_strictly_improves_two
    {p1 p2 r1 r2 w1 w2 : Int}
    (hp1 : 0 < p1) (hp2 : 0 < p2)
    (hr : r2 < r1) (hw : w2 < w1) :
    (p1 * w1 + p2 * w2) * (p1 * r1 + p2 * r2) <
      (p1 + p2) * (p1 * w1 * r1 + p2 * w2 * r2) := by
  have hp12 : 0 < p1 * p2 := Int.mul_pos hp1 hp2
  have hrd : 0 < r1 - r2 := by omega
  have hwd : 0 < w1 - w2 := by omega
  have hprod : 0 < (p1 * p2) * ((r1 - r2) * (w1 - w2)) :=
    Int.mul_pos hp12 (Int.mul_pos hrd hwd)
  have hdiff :
      (p1 + p2) * (p1 * w1 * r1 + p2 * w2 * r2) -
        (p1 * w1 + p2 * w2) * (p1 * r1 + p2 * r2) =
      (p1 * p2) * ((r1 - r2) * (w1 - w2)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.add_mul, Int.mul_add, Int.mul_add]
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    rw [Int.mul_sub, Int.mul_sub, Int.mul_sub]
    have e1 : p1 * (p1 * w1 * r1) = (p1 * w1) * (p1 * r1) := by ac_rfl
    have e2 : p2 * (p2 * w2 * r2) = (p2 * w2) * (p2 * r2) := by ac_rfl
    have e3 : p1 * (p2 * w2 * r2) = p1 * p2 * (r2 * w2) := by ac_rfl
    have e4 : p2 * (p1 * w1 * r1) = p1 * p2 * (r1 * w1) := by ac_rfl
    have e5 : (p1 * w1) * (p2 * r2) = p1 * p2 * (r2 * w1) := by ac_rfl
    have e6 : (p2 * w2) * (p1 * r1) = p1 * p2 * (r1 * w2) := by ac_rfl
    rw [e1, e2, e3, e4, e5, e6]
    omega
  omega

/-! ## 3. 100%-Dataset Nested K-Fold OOF + Inner Early-Stopping Scaffold Disjointness -/

section FullDatasetNestedOOF
variable {Mol Scaf : Type} {K : Nat}

/-- Outer OOF validation split for fold `k` covering 100% of dataset when unioned over `k`. -/
def inOuterOOF (scaf : Mol → Scaf) (foldOf : Scaf → Fin K) (k : Fin K) (m : Mol) : Prop :=
  foldOf (scaf m) = k

/-- Inner early-stopping validation split for fold `k` (scaffold-grouped, strictly outside fold `k`). -/
def inInnerEarlyStop (scaf : Mol → Scaf) (foldOf : Scaf → Fin K)
    (isInnerVal : Fin K → Scaf → Bool) (k : Fin K) (m : Mol) : Prop :=
  foldOf (scaf m) ≠ k ∧ isInnerVal k (scaf m) = true

/-- Inner training fit split for fold `k`. -/
def inInnerFit (scaf : Mol → Scaf) (foldOf : Scaf → Fin K)
    (isInnerVal : Fin K → Scaf → Bool) (k : Fin K) (m : Mol) : Prop :=
  foldOf (scaf m) ≠ k ∧ isInnerVal k (scaf m) = false

/-- **100% Dataset OOF Coverage**: Every molecule `m` in the entire training dataset
    is evaluated out-of-fold in its unique fold `k = foldOf (scaf m)`. -/
theorem fullDataset_every_molecule_has_unique_oof
    (scaf : Mol → Scaf) (foldOf : Scaf → Fin K) (m : Mol) :
    inOuterOOF scaf foldOf (foldOf (scaf m)) m ∧
    ∀ k : Fin K, inOuterOOF scaf foldOf k m → k = foldOf (scaf m) := by
  refine ⟨rfl, ?_⟩
  intro k hk
  exact hk.symm

/-- **Exact 3-Way Partition per Fold**: For any outer fold `k`, every molecule `m` in 100%
    of the dataset belongs to at least one of `{OuterOOF, InnerEarlyStop, InnerFit}`. -/
theorem fullDataset_threeWay_cover
    (scaf : Mol → Scaf) (foldOf : Scaf → Fin K)
    (isInnerVal : Fin K → Scaf → Bool) (k : Fin K) (m : Mol) :
    inOuterOOF scaf foldOf k m ∨
    inInnerEarlyStop scaf foldOf isInnerVal k m ∨
    inInnerFit scaf foldOf isInnerVal k m := by
  by_cases hk : foldOf (scaf m) = k
  · exact Or.inl hk
  · cases hval : isInnerVal k (scaf m)
    · exact Or.inr (Or.inr ⟨hk, hval⟩)
    · exact Or.inr (Or.inl ⟨hk, hval⟩)

/-- **Zero Murcko-Scaffold Leakage (`InnerFit ∩ OuterOOF = ∅` on Scaffolds)**. -/
theorem nestedOOF_fit_disjoint_oof
    (scaf : Mol → Scaf) (foldOf : Scaf → Fin K)
    (isInnerVal : Fin K → Scaf → Bool) {k : Fin K} {mFit mOOF : Mol}
    (hFit : inInnerFit scaf foldOf isInnerVal k mFit)
    (hOOF : inOuterOOF scaf foldOf k mOOF) :
    scaf mFit ≠ scaf mOOF := by
  intro heq
  apply hFit.1
  rw [heq]
  exact hOOF

/-- **Zero Murcko-Scaffold Leakage (`InnerEarlyStop ∩ OuterOOF = ∅` on Scaffolds)**. -/
theorem nestedOOF_earlyStop_disjoint_oof
    (scaf : Mol → Scaf) (foldOf : Scaf → Fin K)
    (isInnerVal : Fin K → Scaf → Bool) {k : Fin K} {mVal mOOF : Mol}
    (hVal : inInnerEarlyStop scaf foldOf isInnerVal k mVal)
    (hOOF : inOuterOOF scaf foldOf k mOOF) :
    scaf mVal ≠ scaf mOOF := by
  intro heq
  apply hVal.1
  rw [heq]
  exact hOOF

/-- **Zero Murcko-Scaffold Leakage (`InnerFit ∩ InnerEarlyStop = ∅` on Scaffolds)**:
    Early stopping never sees a scaffold present in `InnerFit`. -/
theorem nestedOOF_fit_disjoint_earlyStop
    (scaf : Mol → Scaf) (foldOf : Scaf → Fin K)
    (isInnerVal : Fin K → Scaf → Bool) {k : Fin K} {mFit mVal : Mol}
    (hFit : inInnerFit scaf foldOf isInnerVal k mFit)
    (hVal : inInnerEarlyStop scaf foldOf isInnerVal k mVal) :
    scaf mFit ≠ scaf mVal := by
  intro heq
  have h1 := hFit.2
  have h2 := hVal.2
  rw [heq] at h1
  rw [h1] at h2
  cases h2

end FullDatasetNestedOOF

/-! ## 4. Early-Stopping Best-Checkpoint Optimality -/

/-- State of an early-stopping monitor maximizing a validation metric (e.g., Spectral Entropy Similarity). -/
structure EarlyStopState where
  bestStep : Nat
  bestScore : Int
  badEpochs : Nat
  stopped : Bool
  visited : List (Nat × Int)
  deriving DecidableEq, Repr

/-- Advance early-stopping monitor by one `(step, score)` evaluation under `patience ≥ 1`. -/
def earlyStopStep (patience : Nat) (st : EarlyStopState) (ev : Nat × Int) : EarlyStopState :=
  if st.stopped then
    st
  else if st.bestScore < ev.2 then
    { bestStep := ev.1
      bestScore := ev.2
      badEpochs := 0
      stopped := false
      visited := ev :: st.visited }
  else
    let bad' := st.badEpochs + 1
    { bestStep := st.bestStep
      bestScore := st.bestScore
      badEpochs := bad'
      stopped := decide (patience ≤ bad')
      visited := ev :: st.visited }

/-- Fold early-stopping monitor over a sequence of validation evaluations starting from `ev0`. -/
def runEarlyStop (patience : Nat) (ev0 : Nat × Int) (rest : List (Nat × Int)) : EarlyStopState :=
  rest.foldl (earlyStopStep patience)
    { bestStep := ev0.1, bestScore := ev0.2, badEpochs := 0, stopped := false, visited := [ev0] }

/-- Invariant preserved by every `earlyStopStep`: `bestScore` dominates every visited evaluation
    and is achieved at `(bestStep, bestScore) ∈ visited`. -/
theorem earlyStopStep_preserves_opt
    (patience : Nat) (st : EarlyStopState) (ev : Nat × Int)
    (h_ach : (st.bestStep, st.bestScore) ∈ st.visited)
    (h_dom : ∀ p ∈ st.visited, p.2 ≤ st.bestScore) :
    let st' := earlyStopStep patience st ev
    (st'.bestStep, st'.bestScore) ∈ st'.visited ∧
    ∀ p ∈ st'.visited, p.2 ≤ st'.bestScore := by
  dsimp only
  unfold earlyStopStep
  split
  · exact ⟨h_ach, h_dom⟩
  · split
    · rename_i _ h_imp
      refine ⟨by simp, ?_⟩
      intro p hp
      simp at hp ⊢
      rcases hp with rfl | hp_old
      · omega
      · have hold := h_dom p hp_old
        omega
    · rename_i _ h_not_imp
      refine ⟨by simp [h_ach], ?_⟩
      intro p hp
      simp at hp ⊢
      rcases hp with rfl | hp_old
      · omega
      · exact h_dom p hp_old

/-- **Early-Stopping Best-Checkpoint Optimality**:
    Across any evaluation trace `ev0 :: rest`, `runEarlyStop` tracks an achieved checkpoint
    `(bestStep, bestScore)` whose validation score dominates or equals every evaluated step
    up to termination. -/
theorem runEarlyStop_optimal
    (patience : Nat) (ev0 : Nat × Int) (rest : List (Nat × Int)) :
    let st := runEarlyStop patience ev0 rest
    (st.bestStep, st.bestScore) ∈ st.visited ∧
    ∀ p ∈ st.visited, p.2 ≤ st.bestScore := by
  unfold runEarlyStop
  suffices ∀ (st0 : EarlyStopState),
      (st0.bestStep, st0.bestScore) ∈ st0.visited →
      (∀ p ∈ st0.visited, p.2 ≤ st0.bestScore) →
      let st := rest.foldl (earlyStopStep patience) st0
      (st.bestStep, st.bestScore) ∈ st.visited ∧
      ∀ p ∈ st.visited, p.2 ≤ st.bestScore by
    exact this _ (by simp) (by intro p hp; simp at hp ⊢; subst hp; omega)
  induction rest with
  | nil =>
      intro st0 h_ach h_dom
      exact ⟨h_ach, h_dom⟩
  | cons ev tl ih =>
      intro st0 h_ach h_dom
      simp only [List.foldl_cons]
      have h_step := earlyStopStep_preserves_opt patience st0 ev h_ach h_dom
      exact ih (earlyStopStep patience st0 ev) h_step.1 h_step.2

end MotifDecoder
