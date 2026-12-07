import MotifDecoder.Mask
import MotifDecoder.Connectivity
import MotifDecoder.Grammar
import MotifDecoder.Bridge
import MotifDecoder.Lookahead
import MotifDecoder.DynamicState
import MotifDecoder.SearchTheory
import MotifDecoder.SpectralEntropyOOF
import MotifDecoder.RemediationMechanisms
import MotifDecoder.RemainingGapMechanisms
/-! `#print axioms` for every main theorem; the output is recorded in REPORT.md. -/
open MotifDecoder

-- the model
#print axioms step_iff
#print axioms reachBy_iff_run
#print axioms reachable_iff
#print axioms check_ok_iff
#print axioms check_error
-- item 1
#print axioms ReachBy.wf
#print axioms ReachBy.inv
-- item 2
#print axioms nth_attach_src
#print axioms nth_attach_dst
#print axioms nth_attach_other
#print axioms ReachBy.valence
#print axioms ReachBy.orderSum_bonds
#print axioms ReachBy.valence_total
#print axioms ReachBy.free_le_orig
-- item 3
#print axioms ReachBy.natoms_eq
#print axioms ReachBy.nbonds_eq
#print axioms ReachBy.nbonds_eq'
#print axioms ReachBy.cyclomatic_int
#print axioms ReachBy.cyclomatic
-- item 4
#print axioms ReachBy.count_eq
#print axioms ReachBy.fits_iff
#print axioms finished_some_iff
#print axioms AcceptedAs.budget
#print axioms AcceptedAs.budget_motifs
-- item 5
#print axioms end_allowed_in_body
#print axioms entry_exists
#print axioms bond_one_allowed
#print axioms ReachBy.bond_one_allowed
#print axioms AcceptedAs.length_eq
#print axioms Accepted.length_eq
#print axioms AcceptedAs.added_eq
#print axioms AcceptedAs.attachOrder_eq
#print axioms ReachBy.progress
#print axioms done_nothing_allowed
-- item 6
#print axioms ReachBy.connected
#print axioms ReachBy.connected_pair
#print axioms ReachBy.natoms_pos
-- item 7
#print axioms parse_serialize
#print axioms serialize_injective
#print axioms serialize_of_parse
#print axioms parse_eq_some_iff
-- beyond the list: the machine only accepts sentences of the grammar
#print axioms Accepted.exists_tree
#print axioms Accepted.parses
-- hybrid motif + ring-closure + dipolar machine & lookahead pruning soundness
#print axioms computedBounds_wf
#print axioms rdbeTwoInterval_iff_lookaheadOK
#print axioms AcceptedBase.netCharge_zero
#print axioms lookaheadOK_step_backward
#print axioms completable_lookaheadOK
#print axioms stepLookahead_complete
#print axioms acceptedLookahead_iff_acceptedBase
#print axioms acceptedLookahead_computeBounds_iff
#print axioms pure_accepted_implies_acceptedLookahead
-- multi-fingerprint conditioning (no PubChem), dynamic step state & OOF scaffold disjointness
#print axioms familyRange_nonempty
#print axioms familyRanges_disjoint
#print axioms familyOfBit_eq_some_iff
#print axioms familyOfBit_complete
#print axioms familyOfBit_out_of_range
#print axioms signedBucket_partition
#print axioms safeMaskRow_has_valid
#print axioms safeMaskRow_eq_of_any
#print axioms remElem_antitone_append
#print axioms remElem_exact_append
#print axioms remElem_eq_zero_iff
#print axioms pushMotifBits_monotone
#print axioms unsatPosCount_le_totalPosCount
#print axioms unsatPosCount_antitone_push
#print axioms negViolatedCount_monotone_push
#print axioms oof_unique_fold
#print axioms oof_excludes_own_molecule
#print axioms oof_scaffold_disjoint
#print axioms holdout_scaffold_disjoint_all_folds
-- search counterexamples (H0, H1, H2) & alternative generation soundness (H4, H5)
#print axioms beam_fanout_extinguishes_root
#print axioms stratifiedSelect_preserves_every_nonempty_group
#print axioms openValence_bit_nonmonotone
#print axioms hardOffPruning_rejects_target_with_false_negative
#print axioms bernoulliLogOdds_antiSelects_subhalf
#print axioms continuousTanimoto_improves_iff
#print axioms potentialDiff_telescopes
#print axioms prefixResampling_accepted
#print axioms hybridTokens_exceeds_fiveHeavy
#print axioms hybridTokens_within_sixHeavyPlus16
#print axioms decoupledScore_preserves_rawLogProb
-- spectral entropy similarity, advantage-weighted policy improvement, 100% OOF & early stopping
#print axioms spectralEntropySim_symm
#print axioms spectralEntropySim_self
#print axioms spectralEntropySim_bounds
#print axioms neutralLossBin_in_bounds
#print axioms advantageWeighted_improves_expected_reward
#print axioms advantageWeighted_strictly_improves_two
#print axioms fullDataset_every_molecule_has_unique_oof
#print axioms fullDataset_threeWay_cover
#print axioms nestedOOF_fit_disjoint_oof
#print axioms nestedOOF_earlyStop_disjoint_oof
#print axioms nestedOOF_fit_disjoint_earlyStop
#print axioms runEarlyStop_optimal
-- root-cause structural mechanisms (M1-M6) & remediation/falsification theorems (R1-R6)
#print axioms unmaskedPartition_strict_gt_masked
#print axioms maskedScale_preserves_order
#print axioms cfg_reverses_inversion_iff
#print axioms cfg_amplifies_noisy_evidence_inversion
#print axioms ascendingTieBreak_evicts_upper_families
#print axioms stratifiedQuota_retains_active_family
#print axioms pmiCrossDelta_eq_scaled_excess
#print axioms ctan_rewards_subprior_decoy_bit
#print axioms pmi_rewards_rare_subhalf_true_bit
#print axioms contrastiveStep_shrinks_decoy_margin
-- remaining-gap mechanisms (GM1-GM6) & falsification theorems (G1a/b, G2, G5a, G6a, G7)
#print axioms gap_exact_recall_ranking_decomp
#print axioms reranker_bounded_by_pool_recall
#print axioms crossSpecGlobalTopK_starves_weak_spectrum
#print axioms perSpecQuota_retains_active_spectrum
#print axioms contrastiveMargin_cancels_shared_bits
#print axioms marginalFactorization_indistinguishable_xor
#print axioms heuristicBias_inverts_calibrated_logit
#print axioms graftedVocab_preserves_core_margin
