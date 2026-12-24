import Std

namespace PromptSpace

abbrev Prompt (V : Nat) := List (Fin V)

def layer (V : Nat) : Nat → List (Prompt V)
  | 0 => [[]]
  | n+1 => (List.finRange V).flatMap fun t => (layer V n).map (t :: ·)

def window (V : Nat) : Nat → List (Prompt V)
  | 0 => layer V 0
  | n+1 => window V n ++ layer V (n+1)

theorem layer_mem {V n : Nat} (p : Prompt V) :
    p ∈ layer V n ↔ p.length = n := by
  induction n generalizing p with
  | zero => simp [layer]
  | succ n ih =>
    cases p with
    | nil => simp [layer]
    | cons t ts => simp [layer, List.mem_flatMap, ih, List.mem_finRange]

theorem layer_length (V n : Nat) : (layer V n).length = V ^ n := by
  induction n with
  | zero => simp [layer]
  | succ n ih =>
    simp [layer, List.length_flatMap, ih, List.map_const', Nat.pow_succ, Nat.mul_comm]

theorem layer_distinct (V n : Nat) : (layer V n).Nodup := by
  induction n with
  | zero => simp [layer]
  | succ n ih =>
    rw [layer, List.Nodup, List.pairwise_flatMap]
    constructor
    · intro a _
      rw [List.pairwise_map]
      exact ih.imp fun h eq => h (List.cons.inj eq).2
    · apply (List.nodup_finRange V).imp
      intro a b h x hx y hy eq
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hy
      exact h (List.cons.inj eq).1

theorem window_mem {V n : Nat} (p : Prompt V) :
    p ∈ window V n ↔ p.length ≤ n := by
  induction n with
  | zero => simp [window, layer_mem]
  | succ n ih => rw [window, List.mem_append, ih, layer_mem]; omega

theorem window_distinct (V n : Nat) : (window V n).Nodup := by
  induction n with
  | zero => exact layer_distinct V 0
  | succ n ih =>
    rw [window, List.nodup_append]
    refine ⟨ih, layer_distinct _ _, ?_⟩
    intro x hx y hy eq
    subst y
    have := (window_mem x).mp hx
    have := (layer_mem x).mp hy
    omega

def count (V : Nat) : Nat → Nat
  | 0 => 1
  | n+1 => count V n + V ^ (n+1)

theorem window_length (V n : Nat) : (window V n).length = count V n := by
  induction n with
  | zero => simp [window, layer_length, count]
  | succ n ih => rw [window, List.length_append, ih, layer_length, count]

/- All task-dependent information crossing the cut is the ordered list of packets.
   Instructions, role IDs and tool menus must be encoded too if they vary.
   Each slot admits the empty word. An idle slot needs an unambiguous encoding.
   This is a necessary bound, not a claim that the model can decode all packets. -/
variable {X Y : Type} {V : Nat}

def tuples (caps : List Nat) (V : Nat) : List (List (Prompt V)) :=
  match caps with
  | [] => [[]]
  | c :: cs => (window V c).flatMap fun p => (tuples cs V).map (p :: ·)

theorem tuple_count (caps : List Nat) (V : Nat) :
    (tuples caps V).length = (caps.map (count V)).prod := by
  induction caps with
  | nil => simp [tuples]
  | cons c cs ih =>
    simp [tuples, List.length_flatMap, ih, List.map_const', window_length]

inductive Within : List (Prompt V) → List Nat → Prop where
  | nil : Within [] []
  | cons {p : Prompt V} {c : Nat} {ps cs} : p.length ≤ c → Within ps cs → Within (p :: ps) (c :: cs)

theorem fits {packets : List (Prompt V)} {caps : List Nat}
    (h : Within packets caps) :
    packets ∈ tuples caps V := by
  induction h with
  | nil => simp [tuples]
  | @cons p c ps cs hp _ ih =>
    rw [tuples, List.mem_flatMap]
    exact ⟨p, (window_mem _).mpr hp, List.mem_map.mpr ⟨ps, ih, rfl⟩⟩

theorem cut_bound (tasks : List X) (required : X → Y) (send : X → List (Prompt V))
    (caps : List Nat) (decode : List (Prompt V) → Y)
    (bound : ∀ x, Within (send x) caps)
    (correct : ∀ x, decode (send x) = required x)
    (distinct : (tasks.map required).Nodup) :
    tasks.length ≤ (caps.map (count V)).prod := by
  have sub : tasks.map required ⊆ (tuples caps V).map decode := by
    intro y hy
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
    exact List.mem_map.mpr ⟨send x, fits (bound x), correct x⟩
  simpa [tuple_count] using distinct.length_le_of_subset sub

/- Broadcast can feed any finite adaptive computation, including resampling,
   as long as all of its other inputs (including random tape) are held fixed. -/
theorem broadcast_bound (tasks : List X) (required : X → Y) (send : X → Prompt V)
    (cap : Nat) (swarm : Prompt V → Y)
    (bound : ∀ x, (send x).length ≤ cap)
    (correct : ∀ x, swarm (send x) = required x)
    (distinct : (tasks.map required).Nodup) :
    tasks.length ≤ count V cap := by
  have sub : tasks.map required ⊆ (window V cap).map swarm := by
    intro y hy
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
    exact List.mem_map.mpr ⟨send x, (window_mem _).mpr (bound x), correct x⟩
  simpa [window_length] using distinct.length_le_of_subset sub

/- A tool can be queried interactively. Count only the answer history, since
   the next question is determined by the controller, packet and previous replies.
   Branch-specific tools may stop early. B bounds distinct transcripts per packet. -/
theorem with_tools {H : Type}
    (tasks : List X) (required : X → Y) (send : X → Prompt V) (cap B : Nat)
    (histories : Prompt V → List H) (observed : X → H) (swarm : Prompt V → H → Y)
    (bound : ∀ x, (send x).length ≤ cap)
    (possible : ∀ x, observed x ∈ histories (send x))
    (width : ∀ p, (histories p).length ≤ B)
    (correct : ∀ x, swarm (send x) (observed x) = required x)
    (distinct : (tasks.map required).Nodup) :
    tasks.length ≤ count V cap * B := by
  let outputs := fun p => (histories p).map (swarm p)
  have size : ∀ ps : List (Prompt V), (ps.flatMap outputs).length ≤ ps.length * B := by
    intro ps
    induction ps with
    | nil => simp
    | cons p ps ih =>
      rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.succ_mul]
      have h : (outputs p).length ≤ B := by simpa [outputs] using width p
      omega
  have sub : tasks.map required ⊆ (window V cap).flatMap outputs := by
    intro y hy
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
    exact List.mem_flatMap.mpr ⟨send x, (window_mem _).mpr (bound x),
      List.mem_map.mpr ⟨observed x, possible x, correct x⟩⟩
  simpa [window_length] using Nat.le_trans (distinct.length_le_of_subset sub) (size _)

/- A per-task exact answer is stricter than a pass set. For general acceptance
   the packets can merge tasks exactly when acceptable outputs intersect in
   EVERY fiber. Pairwise overlap is insufficient. -/
theorem feasible_iff {P : Type}
    (send : X → P) (accept : X → Y → Prop) :
    (∃ run : P → Y, ∀ x, accept x (run (send x))) ↔
    (∀ p, ∃ y, ∀ x, send x = p → accept x y) := by
  constructor
  · rintro ⟨run, h⟩ p
    refine ⟨run p, ?_⟩
    intro x hx
    rw [← hx]
    exact h x
  · intro h
    exact ⟨fun p => Classical.choose (h p), fun x => Classical.choose_spec (h (send x)) x rfl⟩

/- Each of three tasks forbids a different output. Any two are compatible. -/
theorem pairwise_not_joint :
    (∀ a b : Fin 3, ∃ y : Fin 3, a ≠ y ∧ b ≠ y) ∧
    ¬ (∃ run : Unit → Fin 3, ∀ x : Fin 3, x ≠ run ()) := by
  constructor
  · decide
  · rintro ⟨run, h⟩
    exact h (run ()) rfl

#print axioms broadcast_bound
#print axioms with_tools
#print axioms feasible_iff
#print axioms pairwise_not_joint
#print axioms layer_length
#print axioms window_distinct
#print axioms window_length
#print axioms cut_bound
end PromptSpace

namespace PromptSpace
variable {X Y P Z : Type}

/- A fixed random tape determines the controller and all its workers. The union
   of candidate lists over possible observations bounds even an oracle selector.
   A tape may encode correlated draws. The same list of tapes is used on every
   task, independently of the answer. Arithmetic uses counts, no real axioms. -/
def hits [DecidableEq Y] (tasks : List X) (label : X → Y) (send : X → P)
    (bank : P → Z → List Y) (z : Z) :=
  tasks.filter fun x => decide (label x ∈ bank (send x) z)

theorem one_tape [DecidableEq Y] (tasks : List X) (label : X → Y) (send : X → P)
    (obs : List P) (bank : P → Z → List Y) (z : Z) (k : Nat)
    (possible : ∀ x, send x ∈ obs)
    (capacity : ∀ p, (bank p z).length ≤ k)
    (distinct : (tasks.map label).Nodup) :
    (hits tasks label send bank z).length ≤ obs.length * k := by
  let solutions := hits tasks label send bank z
  have nodup : (solutions.map label).Nodup :=
    (List.filter_sublist.map label).nodup distinct
  have cover : solutions.map label ⊆ obs.flatMap (fun p => bank p z) := by
    intro y hy
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
    exact List.mem_flatMap.mpr ⟨send x, possible x, of_decide_eq_true (List.mem_filter.mp hx).2⟩
  have total : ∀ ps : List P, (ps.flatMap (fun p => bank p z)).length ≤ ps.length * k := by
    intro ps
    induction ps with
    | nil => simp
    | cons p ps ih =>
      rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.succ_mul]
      have := capacity p
      omega
  have bound := Nat.le_trans (nodup.length_le_of_subset cover) (total obs)
  rw [List.length_map] at bound
  exact bound

theorem average_coverage [DecidableEq Y] (tasks : List X) (label : X → Y) (send : X → P)
    (obs : List P) (bank : P → Z → List Y) (tapes : List Z) (k : Nat)
    (possible : ∀ x, send x ∈ obs)
    (capacity : ∀ p z, (bank p z).length ≤ k)
    (distinct : (tasks.map label).Nodup) :
    (tapes.map fun z => (hits tasks label send bank z).length).sum ≤
      tapes.length * (obs.length * k) := by
  induction tapes with
  | nil => simp
  | cons z zs ih =>
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    have := one_tape tasks label send obs bank z k possible (fun p => capacity p z) distinct
    omega

/- A check revealing only equality can itself identify an answer. Along the
   all-negative path record all tested guesses and the final untested guess.
   At most q+1 different answers can possibly succeed on one observation. -/
inductive Search (Y : Type) where
  | output (y : Y)
  | ask (guess : Y) (onMatch onMiss : Search Y)

def solve [DecidableEq Y] (target : Y) : Search Y → Y
  | .output y => y
  | .ask g yes no => if target = g then solve target yes else solve target no

def misses : Search Y → List Y
  | .output y => [y]
  | .ask g _ no => g :: misses no

theorem successful_on_path [DecidableEq Y] (target : Y) (tree : Search Y)
    (ok : solve target tree = target) : target ∈ misses tree := by
  induction tree with
  | output y => simp [solve] at ok; simp [misses, ok]
  | ask g yes no _ ih =>
    rw [misses, List.mem_cons]
    by_cases h : target = g
    · exact Or.inl h
    · exact Or.inr (ih (by simpa [solve, h] using ok))

def depth : Search Y → Nat
  | .output _ => 0
  | .ask _ yes no => 1 + max (depth yes) (depth no)

theorem misses_bound (tree : Search Y) :
    (misses tree).length ≤ depth tree + 1 := by
  induction tree with
  | output y => simp [misses,depth]
  | ask g yes no _ ih =>
    rw [misses, List.length_cons, depth]
    omega

theorem filtered {f g : X → Bool} (xs : List X) (h : ∀ x, f x = true → g x = true) :
    (xs.filter f).length ≤ (xs.filter g).length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    by_cases hf : f x = true
    · simpa [hf, h x hf] using ih
    · by_cases hg : g x = true <;> simp [hf,hg] <;> omega

theorem equality_budget [DecidableEq Y] (tasks : List X) (label : X → Y)
    (send : X → P) (obs : List P) (run : P → Search Y) (q : Nat)
    (possible : ∀ x, send x ∈ obs)
    (bounded : ∀ p, depth (run p) ≤ q)
    (distinct : (tasks.map label).Nodup) :
    (tasks.filter fun x => decide (solve (label x) (run (send x)) = label x)).length ≤
      obs.length * (q + 1) := by
  let bank := fun p (_ : Unit) => misses (run p)
  have size : ∀ p, (bank p ()).length ≤ q + 1 :=
    fun p => Nat.le_trans (misses_bound (run p)) (Nat.add_le_add_right (bounded p) 1)
  have upper := one_tape tasks label send obs bank () (q+1) possible size distinct
  apply Nat.le_trans _ upper
  unfold hits
  apply filtered
  intro x hx
  exact decide_eq_true (successful_on_path _ _ (of_decide_eq_true hx))

#print axioms average_coverage
#print axioms equality_budget
end PromptSpace

namespace PromptSpace
variable {Y : Type}

def guesses (xs : List Y) (fallback : Y) : Search Y :=
  match xs with
  | [] => .output fallback
  | h :: t => .ask h (.output h) (guesses t fallback)

theorem guess_depth (xs : List Y) (fallback : Y) :
    depth (guesses xs fallback) = xs.length := by
  induction xs with
  | nil => rfl
  | cons h t ih => simp [guesses, depth, ih, Nat.add_comm]

theorem guess_hit [DecidableEq Y] (xs : List Y) (fallback y : Y) :
    solve y (guesses xs fallback) = y ↔ y ∈ xs ∨ y = fallback := by
  induction xs with
  | nil => simp [guesses, solve, eq_comm]
  | cons h t ih =>
    by_cases e : y = h
    · simp [guesses, solve, e]
    · simp [guesses, solve, e, ih]

/- A query can still return only one bit, yet tell us which side of a
   partition contains the answer. Count all tasks by their own answer bits. -/
inductive Bits where
  | output (value : List Bool)
  | ask (read : List Bool → Bool) (yes no : Bits)

def runBits (target : List Bool) : Bits → List Bool
  | .output y => y
  | .ask read yes no => if read target then runBits target yes else runBits target no

def bitDepth : Bits → Nat
  | .output _ => 0
  | .ask _ yes no => 1 + max (bitDepth yes) (bitDepth no)

def identify (seen : List Bool) : Nat → Bits
  | 0 => .output seen
  | n+1 => .ask (fun xs => xs[seen.length]?.getD false)
      (identify (seen ++ [true]) n) (identify (seen ++ [false]) n)

theorem bit_depth (n : Nat) (seen : List Bool) :
    bitDepth (identify seen n) = n := by
  induction n generalizing seen with
  | zero => rfl
  | succ n ih => simp [identify, bitDepth, ih, Nat.add_comm]

theorem identify_correct (seen rest : List Bool) :
    runBits (seen ++ rest) (identify seen rest.length) = seen ++ rest := by
  induction rest generalizing seen with
  | nil => simp [identify,runBits]
  | cons b rest ih =>
    have head : (seen ++ b :: rest)[seen.length]? = some b := by
      simp
    have step := ih (seen ++ [b])
    rw [List.append_assoc, List.singleton_append] at step
    cases b <;> simp only [List.length_cons, identify, runBits, head] <;> simp <;> exact step

#print axioms guess_depth
#print axioms guess_hit
#print axioms bit_depth
#print axioms identify_correct
end PromptSpace
