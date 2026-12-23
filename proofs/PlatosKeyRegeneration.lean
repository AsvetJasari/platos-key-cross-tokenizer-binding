-- Elementary metric-space and induction lemmas backing H49a / H49b
-- Self-contained pure Lean 4 (no Mathlib dependency, zero external axioms)
-- Reproduce: lean proofs/PlatosKeyRegeneration.lean

structure MetricSpaceInt (α : Type) where
  dist : α → α → Int
  symm : ∀ x y, dist x y = dist y x
  tri  : ∀ x y z, dist x z ≤ dist x y + dist y z

/-- Theorem 1 (Parallax Obstruction):
If two point configurations have different scaled pairwise distances (metric parallax),
no similarity map with scale s can align them with zero error. -/
theorem parallax_obstruction
    {α β : Type} (mA : MetricSpaceInt α) (mB : MetricSpaceInt β)
    (s : Int) (a₁ a₂ : α) (b₁ b₂ : β)
    (h_parallax : s * mA.dist a₁ a₂ ≠ mB.dist b₁ b₂) :
    ¬ ∃ f : α → β, (∀ x y, mB.dist (f x) (f y) = s * mA.dist x y) ∧ f a₁ = b₁ ∧ f a₂ = b₂ := by
  rintro ⟨f, h_sim, h1, h2⟩
  have h := h_sim a₁ a₂
  rw [h1, h2] at h
  exact h_parallax h.symm

/-- Theorem 2 (Discrete Regeneration / Exact 1-NN Recovery):
If distinct codebook concepts have separation >= Delta and the transfer error satisfies
2 * dist(g_hat, c_star) < Delta, then c_star is strictly closer to g_hat than any other concept c. -/
theorem snap_exact_recovery
    {α : Type} (m : MetricSpaceInt α)
    (Δ : Int) (g_hat c_star c : α)
    (h_sep : Δ ≤ m.dist c_star c)
    (h_err : 2 * m.dist g_hat c_star < Δ) :
    m.dist g_hat c_star < m.dist g_hat c := by
  have h_tri := m.tri c_star g_hat c
  rw [m.symm c_star g_hat] at h_tri
  omega

/-- Theorem 3 (Pythagoras Orthogonal Context-Noise Invariance from H49a):
Adding identical orthogonal context noise n_perp to squared Euclidean distances
leaves the strict nearest-neighbor ordering completely invariant. -/
theorem pythagoras_subspace_invariance
    (d2_proj_star d2_proj_other n_perp : Int) :
    d2_proj_star < d2_proj_other ↔ (d2_proj_star + n_perp) < (d2_proj_other + n_perp) := by
  omega

/-- Theorem 4 (Inductive k-Hop Zero-Drift Regeneration):
If each hop's noisy channel stays inside the safe recovery region of a discrete snap operator,
then chaining k hops preserves the exact discrete state with zero cumulative drift for all k. -/
def regenRelay {α : Type} (step : Nat → α → α) (snap : α → α) : Nat → α → α
  | 0, x => x
  | k + 1, x => snap (step k (regenRelay step snap k x))

theorem multihop_zero_drift
    {α : Type} (step : Nat → α → α) (snap : α → α) (c_star : α)
    (h_safe : ∀ k, snap (step k c_star) = c_star) :
    ∀ k : Nat, regenRelay step snap k c_star = c_star := by
  intro k
  induction k with
  | zero => rfl
  | succ n ih =>
    simp [regenRelay, ih, h_safe n]
