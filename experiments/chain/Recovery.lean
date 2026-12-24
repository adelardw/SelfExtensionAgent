/- Mathematical contract of dependency recovery. A finite host graph
   enumerates direct edges. No assumption about model correctness. -/
namespace Recovery

variable {V : Type} (edge : V → V → Prop) (failed : V → Prop)

inductive Affected : V → Prop where
  | root {v} : failed v → Affected v
  | follow {u v} : Affected u → edge u v → Affected v

theorem minimal (queue : V → Prop)
    (roots : ∀ v, failed v → queue v)
    (closed : ∀ u v, queue u → edge u v → queue v) :
    ∀ v, Affected edge failed v → queue v := by
  intro v h
  induction h with
  | root hf => exact roots _ hf
  | follow _ e ih => exact closed _ _ ih e

def keep (old : V → Prop) (v : V) := old v ∧ ¬Affected edge failed v

theorem no_stale_prerequisite (old : V → Prop) {u v : V}
    (receipt : keep edge failed old v) (needs : edge u v) :
    ¬Affected edge failed u := by
  intro h
  exact receipt.2 (.follow h needs)

theorem maximal_retention (old approved : V → Prop)
    (subset : ∀ v, approved v → old v)
    (healthy : ∀ v, approved v → ¬failed v)
    (parents : ∀ u v, approved v → edge u v → approved u) :
    ∀ v, approved v → keep edge failed old v := by
  intro v hv
  refine ⟨subset _ hv, ?_⟩
  intro ha
  have excluded := minimal edge failed (fun x => ¬approved x)
    (fun x hx ok => healthy x ok hx)
    (fun u v hu e ok => hu (parents u v ok e)) v ha
  exact excluded hv

def ready (pending live : V → Prop) (v : V) :=
  pending v ∧ ∀ u, edge u v → live u ∧ ¬pending u

theorem no_premature_replay (pending live : V → Prop) {u v : V}
    (e : edge u v) (waiting : pending u) : ¬ready edge pending live v :=
  fun h => (h.2 u e).2 waiting

end Recovery
