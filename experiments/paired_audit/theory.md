# The cost of comparing overlapping solver portfolios

Research note for independent review. This is a proposed mathematical result. Priority over earlier work has not been established.

## 1. Decision problem

A task has a vector $x\in\{0,1\}^n$ of frozen binary outcomes. Each coordinate has a fixed sample identity. Reading a fresh coordinate costs one. Given disjoint nonempty private sets $A_1,\dots,A_g$ and a disjoint common set $S$ that may be empty, write

$$Y_j(x)=\bigvee_{i\in S\cup A_j}x_i,\qquad
D(x)=(Y_1-Y_2,\ldots,Y_1-Y_g).$$

We require the exact vector $D$ **on every Boolean input**, including zero-probability inputs. Only the cost objective uses the distribution. A partial assignment certifies the answer when all completions give the same vector. A bit is *relevant* when flipping it changes the vector on some completion. Relevance can only disappear under restriction. A shared hit or a hit in every private set gives the zero vector. All private failures also give zero, regardless of the shared outcomes. These are useful ties even though they need not determine each $Y_j$.

A priority policy $F$ fixes a permutation, skips irrelevant coordinates for free, and stops on a certificate. An adaptive policy $T$ selects a relevant next bit from the transcript. A broader policy $U$ can also ask irrelevant bits for information until a certificate exists. All policies avoid repeats. Given a joint law $P$, let $F_P,T_P,U_P$ denote their respective minimum expected probe counts. In particular $U_P\le T_P\le F_P$. The priority comparator has stronger skipping privileges than a rigid prefix evaluator. Allowing arbitrary context-dependent skips would erase the distinction between priority and adaptive policies.

## 2. Exact finite gap

**Proposition.** With one common bit and two private bits per side,

$$\max_P F_P/T_P=23/18.$$

Equivalently, relative to the optimal priority policy, adaptivity can save at most $5/23$ of expected probes in this setting. Both policies here know the same distribution. This bound does not compare fitted policies under distribution shift.

Label the bits by masks $1,2,4,8,16$ and take $S=1,A_1=6,A_2=24$. A canonical tree branches on any currently relevant bit and recurses on both restrictions. There are 2,080 such trees and 120 priority orders. For each tree $t$ the artifact gives a nonempty integer mixture of orders with positive weights $w_f$ satisfying simultaneously on all 32 rows

$$18\sum_f w_f C_f(x)\le 23\left(\sum_f w_f\right) C_t(x).$$

Summing over a sample and taking a member no more expensive than the weighted average gives one order for the whole sample. The same argument with probabilities in place of multiplicities works for arbitrary real laws. Take the optimal tree. Randomizing over correct trees cannot improve their minimum expected cost. For tightness, assign masses proportional to $1,2,6,5$ at masks $3,5,10,20$ respectively. The minima on these 14 rows are 46 and 36. **All 14 gaps are zero.** Correctness off support is essential. Guessing a constant would otherwise be free.

[Gap.lean](Gap.lean) generates the two families from the truth table. Each integer encodes 32 costs in base 256. At an internal node the bit mask selects the appropriate child byte and increments every byte by one. The depth is at most five so carries cannot couple rows. [Mixtures.lean](Mixtures.lean) supplies the LP witnesses. `sizes`, `sharp` and `certified` use kernel reduction. [Theorem.lean](Theorem.lean) proves `adaptivity_gap` for any list of masks in range, by summing the validated inequalities. The proof statement is about the generated vectors. The correspondence of the vector encoding to an abstract policy semantics and the real-law extension above are mathematical arguments outside Lean.

[Retrieving and checking the certificates](bounds.py) requires only integer arithmetic. For discovery, each tree needs a feasible point of the simplex under 32 linear constraints. The numerical solver is outside the trusted checker. An independent Python enumeration additionally checks 56,064 trees that allow side tests. Every such vector is pointwise dominated by some relevant-only vector, so here $T_P=U_P$. This last assertion is computational and separate from the Lean theorem.

### When the portfolios disagree

Let $q=P(D\ne 0)$. The fraction of informative comparisons changes the maximum attainable gain. The following thresholds are separate exact results. No interpolation between them is assumed.

| Constraint | Max $F_P/T_P$ | Maximum saving relative to priority | Tight sample given as mask × count |
|---|---:|---:|---|
| None | 23/18 | 21.74% | 3 × 1, 5 × 2, 10 × 6, 20 × 5 |
| $q\ge 1/2$ | 29/24 | 17.24% | 2 × 4, 12 × 3, 21 × 1 |
| $q\ge 3/4$ | 61/56 | 8.20% | 2 × 4, 8 × 8, 12 × 3, 21 × 1 |
| $q=1$ | 1 | 0% | any law on disagreement masks |

For each tree use a separate normalized mixture of fixed orders whose average per-row cost is $M_t$. The new [conditional witnesses](conditional.json) satisfy the following two inequalities with different mixtures, one for each threshold. Write $I(x)=1[D(x)\ne0]$.

$$24 M_t(x)+24 I(x)\le 29 C_t(x)+12,$$
$$56 M_t(x)+80 I(x)\le 61 C_t(x)+60.$$

Upon taking expectations the indicator pays for the constant exactly at the stated threshold. For $q=1$, the only possible masks are 2, 4, 6, 8, 16, 24. Every relevant-only tree has exactly the same costs on those six masks as one of four priority orders. The kernel checks `at_least_half`, `at_least_three_quarters`, both sharpness witnesses and `always_different`. Thresholds were chosen after the unconstrained result. No task labels from the replay enter the certificates. The savings are upper bounds for optimal policies given a common distribution. They are not empirical forecasts.

## 3. Scaling with the number of portfolios

**Claim.** For fixed $g\ge2$ and $n$ total bits, taking the worst case over partitions and arbitrary joint laws,

$$\sup F_P/T_P=\Theta_g(n^{1-1/g}),\qquad
\sup F_P/U_P=\Theta_g(n/\log n).$$

The distinction matters when many outcomes are correlated. An irrelevant coordinate can provide information about a relevant one, even though its value can never affect the answer directly.

### Upper bounds

List tests of an optimal tree in breadth-first order, keeping the first occurrence of each coordinate, then append any remaining coordinates. On an input whose path has length $d$, the first $d$ levels contain every bit needed to certify the path's answer. Skipping irrelevant bits is safe. When a coordinate is skipped, both restrictions yield the same residual function, an equality preserved by every subsequent restriction. Thus by the end of that prefix the priority policy has a certificate, even if it did not learn every bit of the path.

A relevant private hit fixes at least one new portfolio to one. A common hit finishes the audit immediately. Thus there are at most $g-1$ nonterminal hit edges on any path. At depth $i$, at most $(i+1)^{g-1}$ internal nodes are possible by the miss/hit recurrence. Hence the prefix has at most $d^g$ tests. For any integer $m$ with $n\le m^g$,

$$C_F(x)\le\min(n,d^g)\le m^{g-1}d.$$

Use $m=\lceil n^{1/g}\rceil$. For the unrestricted tree, replace the prefix size by $2^d-1$. With $k=\lfloor\log_2 n\rfloor\ge1$ we get $k\min(n,2^d-1)\le nd$. For $d\ge k$ this is immediate. Otherwise $k\le d2^{k-d}$ by induction. Both bounds are pointwise for a single order per tree, so averaging needs no independence.

### Lower bounds

**Relevant probes.** Let $S$ be empty and give group $j$ exactly $m^j$ bits. Draw $g$ uniform base-$m$ digits. Group $j$ has a single hit at the address consisting of the first $j$ digits. Knowing the previous address reduces the search to one block of $m$ positions. The adaptive policy probes within that block, hence costs at most $gm$. If any prediction fails, it continues with all remaining relevant bits. This fallback guarantees correctness on every input.

On support all groups pass. Any certificate requires a hit in each group, since letting one unconfirmed group fail can change the vector. The last address is uniform over $m^g$ labels. A fixed order must inspect an average of $(m^g+1)/2$ labels within that group before finding its hit. No untested label in the group becomes irrelevant before that hit on these inputs. Thus the ratio is at least $m^{g-1}/(2g)$. Here $n=\sum_{j=1}^g m^j$. To fill intermediate sizes take $m=\lfloor(n/g)^{1/g}\rfloor$ and pad a private group with zero-on-support candidates searched last. The lower bound on ranks within the original labels persists.

**Side tests.** Put a sentinel and $b$ address bits in the first group, and $2^b$ labels in the second. Other groups have one sentinel each. On support every sentinel is one and a uniform address indexes the only hit in the second group. Checking sentinels, reading the address after the first group is already resolved, and verifying the predicted label costs $b+g-1$ probes. Fall back to exhaustive relevant tests if necessary. A priority policy still pays at least $(2^b+1)/2$ in expectation in the second group. Taking $b=\lfloor\log_2(n/2)\rfloor$ for sufficiently large $n$ and padding with zeros gives the second lower bound. If a nonempty common set is required, add a shared always-zero bit. This changes neither rate.

Both examples deliberately concentrate on ties. For any fixed finite instance, mixing in an arbitrarily small full-support distribution approaches the same ratio by continuity of a minimum of finitely many linear costs. This observation does not imply robustness to a fixed amount of noise as $n$ grows.

### Proof boundary

[Scaling.lean](Scaling.lean) proves path inclusion, breadth bounds, the conditional factor inequalities, rank sums under permutation and the conditional lower comparison for $g$ groups. `budget t k` means a bound on nonterminal hit edges. Deriving it from the portfolio semantics, skipping irrelevant bits, padding, the probabilistic constructions and the asymptotic statements are outside Lean. [scaling.py](scaling.py) checks the finite constructions on their support for [17 sizes](scaling.json), with rank-based accounting for fixed policies. It does not simulate off-support fallback. At $g=2,m=16$ the construction gives 35,072 fixed probes versus 4,352 for a feasible adaptive strategy across 256 rows. These numbers characterize a constructed distribution. They do not measure an agent.

## 4. Relation to prior work

The closest theoretical problem is [stochastic Boolean function evaluation and its adaptivity gaps](https://arxiv.org/abs/2208.03810). Its independent-input setting and nonadaptive comparator require care when comparing bounds. [Cost-optimal decision diagrams](https://arxiv.org/abs/2606.24672) also optimize test order. [Decision tree rank](https://arxiv.org/abs/2209.12877) is pertinent to the path-count argument. Neither general decision trees nor linear programming are proposed as new methods. The claims to test for priority are the *specific* sharp constant, the relevance restriction and the matching rates for signed differences on correlated portfolios. A wider prior-art audit, including decision-list and stochastic-cover literature, remains necessary.

In model routing, [RAP](https://arxiv.org/abs/2611.34825), [routing oracles under stochastic decoding](https://arxiv.org/abs/2607.03436) and [selection-valid diagnostics](https://arxiv.org/abs/2608.08265) overlap with the original coverage pilot. The object here is the cost of certifying a paired comparison on fixed samples. Selecting a model before seeing its outcome, estimating accuracy from one noisy label, and improving success through new proposals are separate questions.
