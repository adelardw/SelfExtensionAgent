import Std

/- A fee is paid on each path, including every descendant. Arbitrary natural
   terminal rewards can encode weighted outcomes for fixed transcripts. -/
namespace Harness

variable {X A Q : Type}

structure Game (X A Q : Type) where
  defaultAction : A
  actions : List A
  questions : List Q
  read : Q → X → Bool
  fee : Q → Nat
  reward : X → A → Nat → Nat

inductive Plan (A Q : Type) where
  | act : A → Plan A Q
  | ask : Q → Plan A Q → Plan A Q → Plan A Q

def peak (f : A → Nat) : List A → Nat
  | [] => 0
  | a :: xs => max (f a) (peak f xs)

theorem peak_ge (f : A → Nat) (xs : List A) {a : A} (h : a ∈ xs) :
    f a ≤ peak f xs := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    rw [peak]
    rcases List.mem_cons.mp h with rfl | hm
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih hm) (Nat.le_max_right _ _)

theorem peak_le (f : A → Nat) (xs : List A) (b : Nat) (h : ∀ a ∈ xs, f a ≤ b) :
    peak f xs ≤ b := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    rw [peak, Nat.max_le]
    exact ⟨h x (by simp), ih (fun a ha => h a (by simp [ha]))⟩

theorem peak_witness (f : A → Nat) (xs : List A) (h : 0 < peak f xs) :
    ∃ a ∈ xs, f a = peak f xs := by
  induction xs with
  | nil => simp [peak] at h
  | cons x xs ih =>
    rw [peak] at *
    by_cases e : peak f xs ≤ f x
    · exact ⟨x, by simp, (Nat.max_eq_left e).symm⟩
    · obtain ⟨a,ha,he⟩ := ih (by omega)
      exact ⟨a, by simp [ha], by omega⟩

variable (g : Game X A Q)

def choices := g.defaultAction :: g.actions

def leaf (xs : List X) (b : Nat) (a : A) :=
  (xs.map fun x => g.reward x a b).sum

def fixed (xs : List X) (b : Nat) := peak (leaf g xs b) (choices g)

def left (xs : List X) (q : Q) := xs.filter fun x => !(g.read q x)
def right (xs : List X) (q : Q) := xs.filter (g.read q)
def menu (b : Nat) := g.questions.filter fun q => decide (g.fee q ≤ b)

def legal : Nat → Nat → Plan A Q → Prop
  | _, _, .act a => a ∈ choices g
  | 0, _, .ask _ _ _ => False
  | d+1, b, .ask q l r =>
    q ∈ menu g b ∧ legal d (b-g.fee q) l ∧ legal d (b-g.fee q) r

def run : Plan A Q → X → Nat → Nat
  | .act a, x, b => g.reward x a b
  | .ask q l r, x, b =>
    if g.read q x then run r x (b-g.fee q) else run l x (b-g.fee q)

def score (p : Plan A Q) (xs : List X) (b : Nat) :=
  (xs.map fun x => run g p x b).sum

theorem split (q : Q) (l r : Plan A Q) (xs : List X) (b : Nat) :
    score g (.ask q l r) xs b =
    score g l (left g xs q) (b-g.fee q) + score g r (right g xs q) (b-g.fee q) := by
  unfold score left right
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, ih]
    cases h : g.read q x <;> simp [h, run, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

def value : Nat → List X → Nat → Nat
  | 0, xs, b => fixed g xs b
  | d+1, xs, b => max (fixed g xs b) (peak (fun q =>
      value d (left g xs q) (b-g.fee q) + value d (right g xs q) (b-g.fee q)) (menu g b))

theorem base_le (d : Nat) (xs : List X) (b : Nat) :
    fixed g xs b ≤ value g d xs b := by
  cases d
  · exact Nat.le_refl _
  · rw [value]
    exact Nat.le_max_left _ _

theorem upper (d : Nat) (xs : List X) (b : Nat) (p : Plan A Q)
    (ok : legal g d b p) : score g p xs b ≤ value g d xs b := by
  induction d generalizing xs b p with
  | zero =>
    cases p with
    | act a => exact peak_ge (leaf g xs b) (choices g) ok
    | ask => exact False.elim ok
  | succ d ih =>
    cases p with
    | act a => exact Nat.le_trans (peak_ge (leaf g xs b) (choices g) ok) (base_le g _ xs b)
    | ask q l r =>
      rw [legal] at ok
      rw [split, value]
      exact Nat.le_trans (Nat.add_le_add (ih _ _ l ok.2.1) (ih _ _ r ok.2.2))
        (Nat.le_trans (peak_ge (fun z => value g d (left g xs z) (b-g.fee z) +
          value g d (right g xs z) (b-g.fee z)) (menu g b) ok.1) (Nat.le_max_right _ _))

theorem constant_witness (xs : List X) (b d : Nat) :
    ∃ p, legal g d b p ∧ score g p xs b = fixed g xs b := by
  have h : ∃ a ∈ choices g, leaf g xs b a = fixed g xs b := by
    by_cases e : 0 < fixed g xs b
    · exact peak_witness _ _ e
    · have ha : g.defaultAction ∈ choices g := by simp [choices]
      have hle : leaf g xs b g.defaultAction ≤ fixed g xs b := peak_ge _ _ ha
      exact ⟨_,ha,by omega⟩
  obtain ⟨a,ha,he⟩ := h
  exact ⟨.act a,by cases d <;> exact ha, he⟩

theorem attainable (d : Nat) (xs : List X) (b : Nat) :
    ∃ p, legal g d b p ∧ score g p xs b = value g d xs b := by
  induction d generalizing xs b with
  | zero => exact constant_witness g xs b 0
  | succ d ih =>
    let f := fun q => value g d (left g xs q) (b-g.fee q) +
                        value g d (right g xs q) (b-g.fee q)
    rw [value]
    by_cases e : peak f (menu g b) ≤ fixed g xs b
    · rw [Nat.max_eq_left e]
      exact constant_witness g xs b (d+1)
    · obtain ⟨q,hq,eq⟩ := peak_witness f (menu g b) (by omega)
      obtain ⟨l,hl,el⟩ := ih (left g xs q) (b-g.fee q)
      obtain ⟨r,hr,er⟩ := ih (right g xs q) (b-g.fee q)
      refine ⟨.ask q l r, ?_, ?_⟩
      · exact ⟨hq,hl,hr⟩
      · rw [split,el,er, Nat.max_eq_right (Nat.le_of_not_ge e)]
        exact eq

def continuation (d : Nat) (xs : List X) (b : Nat) (q : Q) :=
  value g d (left g xs q) (b-g.fee q) + value g d (right g xs q) (b-g.fee q)

theorem ask_iff (d : Nat) (xs : List X) (b : Nat) :
    fixed g xs b < value g (d+1) xs b ↔
      ∃ q ∈ menu g b, fixed g xs b < continuation g d xs b q := by
  rw [value]
  change fixed g xs b < max (fixed g xs b)
    (peak (continuation g d xs b) (menu g b)) ↔ _
  constructor
  · intro h
    obtain ⟨q,hq,e⟩ := peak_witness (continuation g d xs b) (menu g b) (by omega)
    exact ⟨q,hq,by omega⟩
  · rintro ⟨q,hq,gt⟩
    have := peak_ge (continuation g d xs b) (menu g b) hq
    omega

/- The local gap is charged against optimal continuations. It does not
   blame an early query for mistakes made later by its children. -/
def loss : Nat → List X → Nat → Plan A Q → Nat
  | d, xs, b, .act a => value g d xs b - leaf g xs b a
  | 0, _, _, .ask _ _ _ => 0
  | d+1, xs, b, .ask q l r =>
    (value g (d+1) xs b - continuation g d xs b q) +
    loss d (left g xs q) (b-g.fee q) l + loss d (right g xs q) (b-g.fee q) r

theorem accounting (d : Nat) (xs : List X) (b : Nat) (p : Plan A Q)
    (ok : legal g d b p) :
    score g p xs b + loss g d xs b p = value g d xs b := by
  induction d generalizing xs b p with
  | zero =>
    cases p with
    | act a => exact Nat.add_sub_of_le (upper g 0 xs b (.act a) ok)
    | ask => exact False.elim ok
  | succ d ih =>
    cases p with
    | act a => exact Nat.add_sub_of_le (upper g (d+1) xs b (.act a) ok)
    | ask q l r =>
      rw [legal] at ok
      have h : continuation g d xs b q ≤ value g (d+1) xs b := by
        rw [value]
        exact Nat.le_trans (peak_ge (continuation g d xs b) (menu g b) ok.1)
          (Nat.le_max_right _ _)
      have hl := ih (left g xs q) _ l ok.2.1
      have hr := ih (right g xs q) _ r ok.2.2
      rw [split, loss]
      unfold continuation at *
      omega

def oracle (xs : List X) (b : Nat) :=
  (xs.map fun x => peak (fun a => g.reward x a b) (choices g)).sum

def monotoneBudget := ∀ x a b c, b ≤ c → g.reward x a b ≤ g.reward x a c

theorem oracle_split (xs : List X) (b : Nat) (q : Q) :
    oracle g xs b = oracle g (left g xs q) b + oracle g (right g xs q) b := by
  unfold oracle left right
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, ih]
    cases h : g.read q x <;> simp [h, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem oracle_mono (mono : monotoneBudget g) (xs : List X) (b c : Nat) (le : b ≤ c) :
    oracle g xs b ≤ oracle g xs c := by
  unfold oracle
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    refine Nat.add_le_add (peak_le _ _ _ ?_) ih
    intro a ha
    exact Nat.le_trans (mono x a b c le) (peak_ge (fun z => g.reward x z c) _ ha)

theorem leaf_le (xs : List X) (b : Nat) (a : A) (ha : a ∈ choices g) :
    leaf g xs b a ≤ oracle g xs b := by
  unfold leaf oracle
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (peak_ge (fun z => g.reward x z b) _ ha) ih

theorem ceiling (mono : monotoneBudget g) (xs : List X) (b d : Nat) :
    value g d xs b ≤ oracle g xs b := by
  have f : ∀ ys c, fixed g ys c ≤ oracle g ys c :=
    fun ys c => peak_le _ _ _ (leaf_le g ys c)
  induction d generalizing xs b with
  | zero => exact f xs b
  | succ d ih =>
    rw [value, Nat.max_le]
    refine ⟨f xs b, peak_le _ _ _ ?_⟩
    intro q _
    have h := oracle_mono g mono xs (b-g.fee q) b (Nat.sub_le _ _)
    rw [oracle_split g xs _ q] at h
    exact Nat.le_trans (Nat.add_le_add (ih _ _) (ih _ _)) h

/- At a node the missing oracle reward is exactly the reward destroyed by
   spending the fee plus the two residual child gaps. -/
theorem fee_identity (mono : monotoneBudget g) (xs : List X) (b d : Nat) (q : Q) :
    oracle g xs b - continuation g d xs b q =
    (oracle g xs b - oracle g xs (b-g.fee q)) +
    (oracle g (left g xs q) (b-g.fee q) - value g d (left g xs q) (b-g.fee q)) +
    (oracle g (right g xs q) (b-g.fee q) - value g d (right g xs q) (b-g.fee q)) := by
  have m := oracle_mono g mono xs (b-g.fee q) b (Nat.sub_le _ _)
  have s := oracle_split g xs (b-g.fee q) q
  have l := ceiling g mono (left g xs q) (b-g.fee q) d
  have r := ceiling g mono (right g xs q) (b-g.fee q) d
  unfold continuation
  omega

/- Lossless context merging for any number of actions, including ties. -/
theorem merge_iff (xs : List X) (b : Nat) :
    fixed g xs b = oracle g xs b ↔
    ∃ a ∈ choices g, ∀ x ∈ xs, g.reward x a b =
      peak (fun z => g.reward x z b) (choices g) := by
  constructor
  · intro e
    obtain ⟨a,ha,he⟩ : ∃ a ∈ choices g, leaf g xs b a = fixed g xs b := by
      by_cases pos : 0 < fixed g xs b
      · exact peak_witness _ _ pos
      · have hm : g.defaultAction ∈ choices g := by simp [choices]
        have le : leaf g xs b g.defaultAction ≤ fixed g xs b := peak_ge _ _ hm
        exact ⟨_, hm, by omega⟩
    refine ⟨a,ha,?_⟩
    have eq := he.trans e
    clear he e
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have h := peak_ge (fun z => g.reward x z b) (choices g) ha
      have t := leaf_le g xs b a ha
      change g.reward x a b + leaf g xs b a =
        peak (fun z => g.reward x z b) (choices g) + oracle g xs b at eq
      intro y hy
      rcases List.mem_cons.mp hy with rfl | hm
      · omega
      · exact ih (by omega) y hm
  · rintro ⟨a,ha,h⟩
    apply Nat.le_antisymm (peak_le _ _ _ (leaf_le g xs b))
    have eq : leaf g xs b a = oracle g xs b := by
      unfold leaf oracle
      exact congrArg List.sum (List.map_congr_left h)
    rw [← eq]
    exact peak_ge _ _ ha

/- Even a perfect continuation after paying for q cannot recover a strict
   improvement when the reduced ceiling is already below the stopping score. -/
theorem stop_if_expensive (mono : monotoneBudget g) (xs : List X) (d b : Nat)
    (expensive : ∀ q ∈ menu g b, oracle g xs (b-g.fee q) ≤ fixed g xs b) :
    value g (d+1) xs b = fixed g xs b := by
  apply Nat.le_antisymm _ (base_le g _ xs b)
  rw [value, Nat.max_le]
  refine ⟨Nat.le_refl _, peak_le _ _ _ ?_⟩
  intro q hq
  have h := expensive q hq
  rw [oracle_split g xs _ q] at h
  exact Nat.le_trans (Nat.add_le_add (ceiling g mono _ _ d) (ceiling g mono _ _ d)) h

/- A structural certificate for perfect selection. The definition never
   references the value function or a proposed tree. -/
def shared (xs : List X) (b : Nat) :=
  ∃ a ∈ choices g, ∀ x ∈ xs, g.reward x a b =
    peak (fun z => g.reward x z b) (choices g)

def separable : Nat → List X → Nat → Prop
  | 0, xs, b => shared g xs b
  | d+1, xs, b => shared g xs b ∨ ∃ q ∈ menu g b,
      oracle g xs b = oracle g xs (b-g.fee q) ∧
      separable d (left g xs q) (b-g.fee q) ∧
      separable d (right g xs q) (b-g.fee q)

theorem exact_iff (mono : monotoneBudget g) (xs : List X) (b d : Nat) :
    value g d xs b = oracle g xs b ↔ separable g d xs b := by
  induction d generalizing b xs with
  | zero => exact merge_iff g xs b
  | succ d ih =>
    rw [separable]
    have key (q : Q) :
        continuation g d xs b q = oracle g xs b ↔
          oracle g xs b = oracle g xs (b-g.fee q) ∧
          separable g d (left g xs q) (b-g.fee q) ∧
          separable g d (right g xs q) (b-g.fee q) := by
      rw [continuation]
      have h := oracle_mono g mono xs (b-g.fee q) b (Nat.sub_le _ _)
      have t := oracle_split g xs (b-g.fee q) q
      have l := ceiling g mono (left g xs q) (b-g.fee q) d
      have r := ceiling g mono (right g xs q) (b-g.fee q) d
      constructor
      · intro same
        exact ⟨by omega, (ih _ _).mp (by omega), (ih _ _).mp (by omega)⟩
      · rintro ⟨fee,hl,hr⟩
        rw [(ih _ _).mpr hl, (ih _ _).mpr hr, ← t, ← fee]
    constructor
    · intro h
      let candidates := peak (continuation g d xs b) (menu g b)
      change max (fixed g xs b) candidates = oracle g xs b at h
      rcases Nat.lt_or_ge (fixed g xs b) candidates with lt | ge
      · obtain ⟨q,hq,e⟩ := peak_witness (continuation g d xs b) (menu g b)
          (Nat.lt_of_le_of_lt (Nat.zero_le _) lt)
        rw [Nat.max_eq_right (Nat.le_of_lt lt)] at h
        exact Or.inr ⟨q,hq,(key q).mp (e.trans h)⟩
      · rw [Nat.max_eq_left ge] at h
        exact Or.inl ((merge_iff g xs b).mp h)
    · intro cert
      apply Nat.le_antisymm (ceiling g mono _ _ _)
      rcases cert with done | ⟨q,hq,keep⟩
      · rw [← (merge_iff g xs b).mpr done]
        exact base_le g _ xs b
      · rw [← (key q).mpr keep, value]
        exact Nat.le_trans (peak_ge (continuation g d xs b) _ hq) (Nat.le_max_right _ _)

def free : Game X A Q := { g with fee := fun _ => 0 }

theorem free_upper (mono : monotoneBudget g) (p : Plan A Q) (d b : Nat)
    (ok : legal g d b p) (xs : List X) (c : Nat) (le : b ≤ c) :
    score g p xs b ≤ value (free g) d xs c := by
  induction d generalizing p b xs with
  | zero =>
    cases p with
    | ask => exact False.elim ok
    | act a =>
      have h : leaf g xs b a ≤ leaf g xs c a := by
        unfold leaf
        induction xs with
        | nil => simp
        | cons x xs ih =>
          simp only [List.map_cons, List.sum_cons]
          exact Nat.add_le_add (mono x a b c le) ih
      exact Nat.le_trans h (peak_ge (leaf g xs c) _ ok)
  | succ d ih =>
    cases p with
    | act a =>
      have h : leaf g xs b a ≤ leaf g xs c a := by
        unfold leaf
        induction xs with
        | nil => simp
        | cons x xs ih =>
          simp only [List.map_cons, List.sum_cons]
          exact Nat.add_le_add (mono x a b c le) ih
      exact Nat.le_trans h (Nat.le_trans (peak_ge (leaf g xs c) _ ok)
        (base_le (free g) (d+1) xs c))
    | ask q l r =>
      rw [legal] at ok
      have hq : q ∈ menu (free g) c := by
        exact List.mem_filter.mpr ⟨(List.mem_filter.mp ok.1).1, by simp [free]⟩
      have h := peak_ge (continuation (free g) d xs c) _ hq
      rw [split, value]
      apply Nat.le_trans _ (Nat.le_trans h (Nat.le_max_right _ _))
      exact Nat.add_le_add (ih _ _ ok.2.1 _ (by omega)) (ih _ _ ok.2.2 _ (by omega))

/- A cell is indistinguishable by *every* available question. -/
def homogeneous (xs : List X) :=
  ∀ q ∈ g.questions, ∀ x ∈ xs, ∀ y ∈ xs, g.read q x = g.read q y

theorem cell_bound (xs : List X) (hom : homogeneous g xs) (d b : Nat)
    (p : Plan A Q) (ok : legal (free g) d b p) :
    score (free g) p xs b ≤ fixed g xs b := by
  induction d generalizing p with
  | zero =>
    cases p with
    | act a => exact peak_ge (leaf g xs b) _ ok
    | ask => exact False.elim ok
  | succ d ih =>
    cases p with
    | act a => exact peak_ge (leaf g xs b) _ ok
    | ask q l r =>
      rw [legal] at ok
      by_cases empty : xs = []
      · simp [score,empty]
      obtain ⟨x,hx⟩ := List.exists_mem_of_ne_nil xs empty
      have same := hom q (List.mem_filter.mp ok.1).1 x hx
      have e : score (free g) (.ask q l r) xs b =
          score (free g) (if g.read q x then r else l) xs b := by
        unfold score
        apply congrArg List.sum
        apply List.map_congr_left
        intro y hy
        rw [run]
        change (if g.read q y then run (free g) r y b else run (free g) l y b) = _
        rw [← same y hy]
        cases g.read q x <;> rfl
      rw [e]
      cases h : g.read q x
      · exact ih l ok.2.1
      · exact ih r ok.2.2

def fullInfo (cells : List (List X)) (b : Nat) :=
  (cells.map fun xs => fixed g xs b).sum

theorem information_bound (cells : List (List X)) (hom : ∀ xs ∈ cells, homogeneous g xs)
    (d b : Nat) : value (free g) d cells.flatten b ≤ fullInfo g cells b ∧
      fullInfo g cells b ≤ oracle g cells.flatten b := by
  obtain ⟨p,hp,e⟩ := attainable (free g) d cells.flatten b
  rw [← e]
  clear e
  unfold score fullInfo oracle
  induction cells with
  | nil => simp
  | cons xs tail ih =>
    have t := ih (fun ys h => hom ys (by simp [h]))
    simp only [List.flatten_cons,List.map_append,List.sum_append,List.map_cons,List.sum_cons]
    exact ⟨Nat.add_le_add (cell_bound g xs (hom xs (by simp)) d b p hp) t.1,
      Nat.add_le_add (peak_le _ _ _ (leaf_le g xs b)) t.2⟩

theorem four_gaps (mono : monotoneBudget g) (cells : List (List X))
    (hom : ∀ xs ∈ cells, homogeneous g xs) (d b : Nat) (p : Plan A Q) (ok : legal g d b p) :
    let xs := cells.flatten
    let u := oracle g xs b
    let i := fullInfo g cells b
    let f := value (free g) d xs b
    let v := value g d xs b
    u - score g p xs b = (u-i) + (i-f) + (f-v) + loss g d xs b p := by
  have h := information_bound g cells hom d b
  obtain ⟨best,hb,eq⟩ := attainable g d cells.flatten b
  have le := free_upper g mono best d b hb cells.flatten b (Nat.le_refl _)
  have ac := accounting g d cells.flatten b p ok
  dsimp only
  omega

/- The first bit has no immediate value. Paying for two leaves one unit for
   the terminal action only when the initial budget is at least three. -/
def parity : Game (Bool × Bool) Bool Bool where
  defaultAction := false
  actions := [true]
  questions := [false, true]
  read := fun q x => if q then x.2 else x.1
  fee := fun _ => 1
  reward := fun x a b => if b == 0 then 0 else if a == (x.1 != x.2) then 1 else 0

def four := [(false, false), (false, true), (true, false), (true, true)]

theorem complement :
    value parity 0 four 3 = 2 ∧ value parity 1 four 3 = 2 ∧
    value parity 2 four 3 = 4 ∧ value parity 2 four 2 = 2 := by decide +kernel

/- Each pair has a common best action. The entire cell does not. -/
def overlap : Game Nat Nat Unit where
  defaultAction := 0
  actions := [1, 2]
  questions := []
  read := fun _ _ => false
  fee := fun _ => 0
  reward := fun x a _ => if x == a then 0 else 1

theorem pairwise :
    fixed overlap [0,1] 0 = 2 ∧ fixed overlap [0,2] 0 = 2 ∧
    fixed overlap [1,2] 0 = 2 ∧ fixed overlap [0,1,2] 0 = 2 ∧
    oracle overlap [0,1,2] 0 = 3 := by decide +kernel

/- A frozen three-arm table. Bit 0 = solo, 1 = flat, 2 = adaptive.
   The checker binds the two groupings to the archived verdicts outside Lean.
   No assumption about future generations or the correctness of a grader. -/
def archive : Game Nat Nat Unit :=
  { overlap with reward := fun mask a _ => if mask.testBit a then 1 else 0 }

def caseMasks : List (List Nat) := [[0, 0], [0, 0], [4, 1], [0, 1], [0, 0], [0, 0], [0, 2], [1, 0], [2, 4]]
def domainMasks : List (List Nat) := [[0, 0, 0, 0, 1, 0], [4, 1, 0, 1, 2, 4], [0, 0, 0, 0, 0, 2]]

theorem qwen :
    fixed archive caseMasks.flatten 0 = 3 ∧ fullInfo archive domainMasks 0 = 4 ∧
    fullInfo archive caseMasks 0 = 5 ∧ oracle archive caseMasks.flatten 0 = 7 := by
  decide +kernel

/- Random access as an explicit boundary case for selective communication.
   The environment stores k address bits followed by 2^k private bits. Only
   individual coordinate reads are allowed, each with the same unit price. -/
namespace Address

def readBit (k a : Nat) (data : Nat → Bool) (q : Nat) :=
  if q < k then a.testBit q else data (q-k)

def decode (bits : List Bool) : Nat :=
  bits.foldr (fun b n => b.toNat + 2*n) 0

theorem decode_address (k a : Nat) (small : a < 2^k) :
    decode ((List.range k).map a.testBit) = a := by
  induction k generalizing a with
  | zero =>
    simp only [Nat.pow_zero] at small
    rw [show a = 0 by omega]
    rfl
  | succ k ih =>
    rw [Nat.pow_succ', Nat.mul_comm] at small
    have h := ih (a/2) (Nat.div_lt_of_lt_mul (by omega))
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    change (a.testBit 0).toNat + 2*decode ((List.range k).map
      (fun i => a.testBit i.succ)) = a
    simp only [Nat.testBit_succ,h,Nat.testBit_zero]
    rcases Nat.lt_or_ge (a % 2) 1 with rem | rem
    · simp [Nat.ne_of_lt rem]
      omega
    · simp [show a % 2 = 1 by omega]
      omega

def index (k : Nat) (read : Nat → Bool) := decode ((List.range k).map read)

theorem read_address (k a : Nat) (data : Nat → Bool) (small : a < 2^k) :
    index k (readBit k a data) = a := by
  unfold index
  refine Eq.trans (congrArg decode (List.map_congr_left ?_)) (decode_address k a small)
  intro i hi
  simp [readBit,List.mem_range.mp hi]

theorem essential (k q : Nat) (valid : q < k + 2^k) :
    ∃ (a b : Nat) (x y : Nat → Bool), a < 2^k ∧ b < 2^k ∧ x a ≠ y b ∧
      ∀ i, i ≠ q → readBit k a x i = readBit k b y i := by
  rcases Nat.lt_or_ge q k with h | h
  · let f := fun j : Nat => decide (j ≠ 0)
    refine ⟨0,2^q,f,f,Nat.two_pow_pos _,Nat.pow_lt_pow_right (by decide) h,?_,?_⟩
    · simp [f]
    · intro i ne
      simp [readBit,Ne.symm ne]
  · refine ⟨q-k,q-k,(fun _ => false),(fun j => decide (j = q-k)),
      by omega,by omega,by simp,?_⟩
    intro i ne
    unfold readBit
    split
    · rfl
    · simp [show i-k ≠ q-k by omega]

theorem support_lower (k : Nat) (qs : List Nat)
    (sufficient : ∀ a b (x y : Nat → Bool), a < 2^k → b < 2^k →
      (∀ i ∈ qs, readBit k a x i = readBit k b y i) → x a = y b) :
    k + 2^k ≤ qs.length := by
  have subset : List.range (k+2^k) ⊆ qs := by
    intro q hq
    obtain ⟨a,b,x,y,ha,hb,ne,eq⟩ := essential k q (List.mem_range.mp hq)
    apply Decidable.byContradiction
    intro absent
    apply ne
    apply sufficient a b x y ha hb
    exact fun i hi => eq i (by rintro rfl; exact absent hi)
  simpa using List.nodup_range.length_le_of_subset subset

theorem fixed_lower (k : Nat) (qs : List Nat) (answer : List Bool → Bool)
    (works : ∀ a (data : Nat → Bool), a < 2^k →
      answer (qs.map (readBit k a data)) = data a) :
    k + 2^k ≤ qs.length := by
  apply support_lower
  intro a b x y ha hb eq
  rw [← works a x ha, ← works b y hb]
  exact congrArg answer (List.map_congr_left eq)

def answerAll (k : Nat) (bits : List Bool) :=
  bits[k + decode (bits.take k)]?.getD false

theorem fixed_upper (k : Nat) (a : Nat) (data : Nat → Bool) (small : a < 2^k) :
    answerAll k ((List.range (k + 2^k)).map (readBit k a data)) = data a := by
  have hit := read_address k a data small
  unfold index at hit
  unfold answerAll
  rw [← List.map_take,List.take_range,Nat.min_eq_left (by omega),hit,
      List.getElem?_map,List.getElem?_range (by omega)]
  simp [readBit,show ¬ k+a < k by omega]

def queries : Plan Bool Nat → List Nat
  | .act _ => []
  | .ask q l r => q :: (queries l ++ queries r)

def depth : Plan Bool Nat → Nat
  | .act _ => 0
  | .ask _ l r => max (depth l) (depth r) + 1

def play (read : Nat → Bool) : Plan Bool Nat → Bool
  | .act a => a
  | .ask q l r => if read q then play read r else play read l

def collect : List Nat → (List Bool → Nat) → Plan Bool Nat
  | [], dest => .ask (dest []) (.act false) (.act true)
  | i::is, dest => .ask i (collect is (fun bs => dest (false::bs)))
                          (collect is (fun bs => dest (true::bs)))

theorem collect_spec (qs : List Nat) (dest : List Bool → Nat) (read : Nat → Bool) :
    depth (collect qs dest) = qs.length + 1 ∧
    play read (collect qs dest) = read (dest (qs.map read)) := by
  induction qs generalizing dest with
  | nil => simp [collect,depth,play]
  | cons i qs ih =>
    have l := ih fun bs => dest (false::bs)
    have r := ih fun bs => dest (true::bs)
    cases h : read i <;> simp [collect,depth,play,l,r,h]

def route (k : Nat) := collect (List.range k) (fun bits => k + decode bits)

theorem selective (k : Nat) : depth (route k) = k+1 ∧
    ∀ a (data : Nat → Bool), a < 2^k → play (readBit k a data) (route k) = data a := by
  constructor
  · simpa [route] using (collect_spec (List.range k) (fun bits => k + decode bits)
      (fun _ => false)).1
  intro a data small
  have hit := read_address k a data small
  unfold index at hit
  unfold route
  rw [(collect_spec _ _ _).2, hit]
  simp [readBit,show ¬ k+a < k by omega]

theorem congruent (p : Plan Bool Nat) (r s : Nat → Bool)
    (agree : ∀ i ∈ queries p, r i = s i) : play r p = play s p := by
  induction p with
  | act a => rfl
  | ask q l t ihl iht =>
    have a := ihl fun i hi => agree i (by simp [queries,hi])
    have b := iht fun i hi => agree i (by simp [queries,hi])
    rw [play,play,agree q (by simp [queries]),a,b]

theorem node_bound (p : Plan Bool Nat) : (queries p).length + 1 ≤ 2^(depth p) := by
  induction p with
  | act _ => exact Nat.le_refl _
  | ask q l r hl hr =>
    rw [queries,List.length_cons,List.length_append,depth,Nat.pow_succ]
    have le := Nat.pow_le_pow_right (n:=2) (by decide)
      (Nat.le_max_left (depth l) (depth r))
    have ge := Nat.pow_le_pow_right (n:=2) (by decide)
      (Nat.le_max_right (depth l) (depth r))
    omega

theorem adaptive_lower (k : Nat) (p : Plan Bool Nat)
    (works : ∀ a (data : Nat → Bool), a < 2^k → play (readBit k a data) p = data a) :
    k + 1 ≤ depth p := by
  have enough : k + 2^k ≤ (queries p).length := by
    apply support_lower
    intro a b x y ha hb eq
    rw [← works a x ha, ← works b y hb]
    exact congruent _ _ _ eq
  have bound := node_bound p
  apply Nat.lt_of_not_ge
  intro le
  have := Nat.pow_le_pow_right (n:=2) (by decide) le
  omega

end Address

#print axioms Address.selective
#print axioms Address.fixed_lower
#print axioms Address.fixed_upper
#print axioms Address.adaptive_lower
#print axioms upper
#print axioms attainable
#print axioms ask_iff
#print axioms accounting
#print axioms fee_identity
#print axioms merge_iff
#print axioms stop_if_expensive
#print axioms exact_iff
#print axioms four_gaps
#print axioms complement
#print axioms pairwise
#print axioms qwen

end Harness
