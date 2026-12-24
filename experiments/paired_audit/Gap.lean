import Mixtures

/- For the gap between the ORs of {1,2,4} and {1,8,16}, generate all
   relevance-respecting trees and priority lists. Bits are one-hot labels.
   A cost vector uses one byte per row. Each path costs at most five. -/
namespace Paired
set_option maxHeartbeats 8000000
set_option maxRecDepth 20000

def bits := [1,2,4,8,16]
def rows := List.range 32

def gap (r : Nat) : Int :=
  (if r &&& 7 != 0 then 1 else 0) - (if r &&& 25 != 0 then 1 else 0)

def relevant (seen hits q : Nat) : Bool :=
  (seen &&& q == 0) && rows.any fun i =>
    i &&& seen == hits && gap i != gap (i ^^^ q)

def unitVec := (rows.map (fun i => 256^i)).sum
def mask (q : Nat) := (rows.map fun i => if i &&& q == 0 then 0 else 255 * 256^i).sum
def ask (q miss hit : Nat) :=
  unitVec + ((miss &&& (mask q ^^^ (255 * unitVec))) ||| (hit &&& mask q))

def trees : Nat → Nat → Nat → List Nat
  | 0, _, _ => [0]
  | fuel+1, seen, hits =>
    let qs := bits.filter (relevant seen hits)
    if qs.isEmpty then [0] else
      qs.flatMap fun q =>
        let miss := trees fuel (seen + q) hits
        let hit := trees fuel (seen + q) (hits + q)
        miss.flatMap fun a => hit.map (ask q a)

def orders : Nat → List Nat → List (List Nat)
  | 0, _ => [[]]
  | n+1, qs => qs.flatMap fun q => (orders n (qs.erase q)).map (q :: ·)

def priority : List Nat → Nat → Nat → Nat
  | [], _, _ => 0
  | q::qs, seen, hits =>
    if relevant seen hits q then
      ask q (priority qs (seen+q) hits) (priority qs (seen+q) (hits+q))
    else priority qs seen hits

def adaptive := trees 5 0 0
def fixed := (orders 5 bits).map (fun p => priority p 0 0)
def cost (v i : Nat) := v / 256^i % 256

def charge (v : Nat) (sample : List Nat) := (sample.map (cost v)).sum

def weight (m : Mix) := (m.map Prod.fst).sum
def mixCost (fs : List Nat) (m : Mix) (i : Nat) :=
  (m.map fun (w,j) => w * cost (fs[j]?.getD 0) i).sum

def valid (fs : List Nat) (v : Nat) (m : Mix) : Bool :=
  weight m > 0 && m.all (fun e => e.2 < fs.length) &&
  rows.all fun i => 18 * mixCost fs m i ≤ 23 * weight m * cost v i

def covers (fs : List Nat) : List Nat → List Mix → Bool
  | [], [] => true
  | v::vs, m::ms => valid fs v m && covers fs vs ms
  | _, _ => false

def hard := [3,5,5,10,10,10,10,10,10,20,20,20,20,20]

theorem sizes : adaptive.length = 2080 ∧ fixed.length = 120 := by decide +kernel

theorem sharp : (fixed.map (charge · hard)).min? = some 46 ∧
    (adaptive.map (charge · hard)).min? = some 36 := by decide +kernel

theorem certified : covers fixed adaptive witnesses = true := by decide +kernel

def flag (i : Nat) : Nat := if gap i == 0 then 0 else 1
def different (xs : List Nat) := (xs.map flag).sum

structure Bound where
  num : Nat
  den : Nat
  offset : Nat
  penalty : Nat

def halfGap : Bound := ⟨29,24,12,24⟩
def mostGap : Bound := ⟨61,56,60,80⟩

def good (p : Bound) (fs : List Nat) (v : Nat) (m : Mix) : Bool :=
  weight m > 0 && m.all (fun e => e.2 < fs.length) &&
  rows.all fun i => p.den * mixCost fs m i + weight m * (p.penalty * flag i)
    ≤ weight m * (p.num * cost v i + p.offset)

def coverAt (p : Bound) (fs : List Nat) : List Nat → List Mix → Bool
  | [], [] => true
  | v::vs, m::ms => good p fs v m && coverAt p fs vs ms
  | _, _ => false

def halfRows := [2,2,2,2,12,12,12,21]
def mostRows := [2,2,2,2,8,8,8,8,8,8,8,8,12,12,12,21]

theorem half_sharp : different halfRows = 4 ∧ halfRows.length = 8 ∧
    (fixed.map (charge · halfRows)).min? = some 29 ∧
    (adaptive.map (charge · halfRows)).min? = some 24 := by decide +kernel

theorem most_sharp : different mostRows = 12 ∧ mostRows.length = 16 ∧
    (fixed.map (charge · mostRows)).min? = some 61 ∧
    (adaptive.map (charge · mostRows)).min? = some 56 := by decide +kernel

theorem half_cert : coverAt halfGap fixed adaptive half = true := by decide +kernel
theorem most_cert : coverAt mostGap fixed adaptive threeQuarters = true := by decide +kernel

end Paired
