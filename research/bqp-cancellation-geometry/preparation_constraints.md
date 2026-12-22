# Carrying the preparation through the circuit

**Research note · December 11, 2026**  
Quantum circuit research branch, snapshot dc9b618 (source revision `dc9b6189f7`, [snapshot](README.md))

## Result in plain language

The zero input gives us one equation per wire. We can carry those equations through every gate exactly. Together they identify the actual state, including its phases. There is no explosion in the number of equations or the length of their shared gate description.

The problem moves to how we **use** the equations. This note studies one broad way to connect preparation to measurement. It takes traces of products of the transported input parity checks and the output observable. A trace sums a quantity over an entire basis. The challenge is to isolate the single prepared input in that sum.

* For a polynomial-size menu of transported parity checks, the worst-case order needed for this trace method is **Θ(n/log n)**. Order counts how many check factors enter the same trace, with repetitions. The output observable can appear arbitrarily many times. The lower bound allows exact values and arbitrary processing of all these traces. The upper bound is a bound on order, with no claim of a polynomial number of separate traces.
* A single repeated average of checks achieves that order for the promised decision. Expanding its power in the transported parity basis necessarily uses **all** $2^n$ parities. Collecting equal terms cannot fix that expansion.
* The same average gives a different formulation with a constant separation between the two answers, via the largest eigenvalue of a positive matrix. A constant gap and a short matrix description alone give no fast classical eigenvalue algorithm.

The useful distinction is between retaining an exact system of equations, combining just a few equations, and operating on their entire common solution space. The results are about a specified method. They do not decide P versus BQP. No priority claim is made.

## 1. The equations already exist for every input circuit

Take n wires initialized to zero and an arbitrary sequence of H, X, CX and CCX gates. The probability p of a final one on wire o is at most 1/3 or at least 2/3. Put $U=B_t A_t$, where $A_t$ is the first t gates and $B_t$ the remaining gates. Keep all wires throughout. Define

$$
C_t(s)=A_t Z^s A_t^\dagger,\qquad
F_t=B_t^\dagger Z_o B_t,\qquad
|\psi_t\rangle=A_t|0^n\rangle .
$$

Here s is an n-bit mask and $Z^s$ is the product of Z signs on its selected wires. The $C_t(s)$ are commuting reflections with

$$
C_t(s)C_t(r)=C_t(s\oplus r),\qquad C_t(s)|\psi_t\rangle=|\psi_t\rangle .
$$

The n checks for individual input wires have a unique simultaneous positive ray. Conjugate back by $A_t^\dagger$ to see that all input bits must be zero. In particular,

$$
\rho_t=|\psi_t\rangle\langle\psi_t|
=\prod_{i=1}^n\frac{I+C_t(e_i)}2
=2^{-n}\sum_s C_t(s),\qquad
\mu=\operatorname{Tr}(F_t\rho_t)=1-2p .
$$

**Propagation cost.** When the next gate is G, both $C_t(s)$ and $F_t$ change by the same conjugation $M\mapsto GMG^\dagger$. Store the gate list once, plus the cut and the masks. All these descriptions take polynomial space and polynomial construction time. A conjugated check can be dense as a matrix. A short circuit naming an operator does not supply its entries or its expectation.

Every trace of a word in these operators is invariant under moving the cut. Sweeping over many different cuts cannot add information to those same traces. Cut choice can still change the cost of computing a trace or reveal an additional gate identity.

This extends the [earlier transported-charge calculation](transported_charge_proof.md). There the sum of the n generators had a unique top state. Here we use general products and control the entire remaining spectrum. The previous audit's Pauli obstruction concerned means of physical Pauli strings after preparation information was discarded. Here a transported check can itself be a complicated non-Pauli operator.

## 2. What is being counted?

Fix a menu S of M parity masks. Allow every number of the form

$$
\operatorname{Tr}(W),\quad W\text{ a word in } F_t \text{ and } C_t(s),\ s\in S,
$$

with at most k check occurrences in one word. There is no limit on occurrences of $F_t$. One can also take linear combinations inside or outside a word, subject to this same bound after expansion. The trace here is unnormalized. Exact normalized traces carry the same information since the dimension is known.

A menu is sufficient on a particular circuit if every other permitted circuit on the same wires with the same trace data for that menu has the same promised label. Thus the chooser can inspect all gates, and success requires that the data themselves certify the answer. Treating the menu choice as advice encoding the label, keeping the source gates as additional evidence, using free matrix entries, or supplying the desired expectation on the prepared state falls outside this model. A deterministic adaptive query procedure depending solely on the data has the same issue on its final transcript.

The number of terms in an expansion, the order of a word, the expression depth under repeated squaring, and the bit cost of evaluating a trace are four different quantities.

### An exact upper bound by grouping bits

Partition the input positions into blocks of $b=\max(1,\lfloor\log_2 n\rfloor)$ bits, with a possibly shorter last block. Put all masks supported inside a single block on the menu. This takes at most $\lceil n/b\rceil 2^b$ entries. For each block J its all-zero projector transported to the cut is

$$
P_J=2^{-|J|}\sum_{s:\operatorname{supp}(s)\subseteq J} C_t(s).
$$

Then $\operatorname{Tr}(F_t\prod_J P_J)=\mu$ exactly. Only $\lceil n/b\rceil$ check factors occur in each expanded trace. The direct expansion has $2^n$ choices. This proves the order upper bound for exact prediction and for decision.

## 3. A matching lower bound, even for the winner alone

The argument below gives a transformation of **every** promised computation. Its purpose is to bound the entire trace method, independently of which circuit one might try to solve next.

**Theorem.** Take any source circuit on r wires and append two registers x and y of m wires each, initialized to zero. There is a circuit with the same acceptance probability on $n=r+2m$ wires such that no menu of M checks with

$$
\sum_{j=0}^{\min(k,M)} {M\choose j}<2^{m-1}
$$

can certify its promised label from the trace data in section 2. This holds even if all the allowed traces are given exactly for free. The alternative with the opposite answer is also a polynomial-size circuit over the project gates.

### Step 1. What the traces see

After running the source, toggle its output by $f(x,y)=x\cdot y$ over the binary field using m Toffolis. Since x and y start at zero this changes no actual answer. In input coordinates the measured sign is

$$
F=F_{\rm source}\otimes D_f,\qquad D_f|x,y\rangle=(-1)^{f(x,y)}|x,y\rangle.
$$

Every transported check in these same coordinates is a Z parity. Its auxiliary part is diagonal and commutes with $D_f$. Therefore each trace word factors into a source trace, which can be fully noncommutative, times an auxiliary trace. With an even number of readout occurrences the auxiliary factor is independent of f. With an odd number it is

$$
\sum_{x,y}(-1)^{f(x,y)+s\cdot x+t\cdot y},
$$

where $(s,t)$ is the XOR of the auxiliary masks in that word. Repetitions cancel in pairs. All allowed words together involve at most the displayed binomial sum of distinct auxiliary frequencies. The number of source operations or interleavings of readouts cannot increase this count.

### Step 2. Simultaneously preserve the entire list

For a symmetric binary m-by-m matrix H including its diagonal, change f by flipping its value exactly on $y=Hx$. This includes the prepared all-zero input, so the modified circuit has probability $1-p$. For frequency $(s,t)$ the difference of the two sums is, up to sign,

$$
2\sum_x(-1)^{(\operatorname{diag}(H)+s+Ht)\cdot x}.
$$

Indeed $x^T Hx=\operatorname{diag}(H)\cdot x$ since the off-diagonal terms cancel in pairs. The sum vanishes unless $\operatorname{diag}(H)+Ht=s$.

Choose H uniformly among symmetric matrices for the existence proof. For $t=0$, its diagonal is uniform. For $t\ne0$, the linear map $H\mapsto\operatorname{diag}(H)+Ht$ has image exactly $t^\perp$. Orthogonality follows from the same quadratic identity. To see surjectivity, diagonal entries outside the support of t generate each coordinate there. Fix one pivot in the support. Symmetric off-diagonal pairs joining the pivot to each other supported position generate the even-parity space on the support. Thus any single frequency can reveal the flip with probability at most $2^{1-m}$. The stated strict inequality and the union bound leave a choice of H revealing the flip at none of the frequencies.

This alternative works simultaneously for the whole menu, including every permitted trace word. The starting circuit is fixed before the menu is selected. Only the indistinguishable alternative depends on the menu.

### Step 3. Realize the alternative without a new initialized wire

Apply CNOTs to replace y by $y\oplus Hx$, flip the output if the new y is all zero, then undo the CNOTs. Use X gates for zero controls. For the multiply controlled toggle one can borrow restored x wires. A self-contained polynomial construction splits the controls into two groups with conjunctions a and b. With a borrowed bit d, toggle d by a, toggle the target by db, restore d by a, and toggle the target by db again. The net target toggle is ab for **both** values of the borrowed bit. Recurse with group sizes $\lceil m/2\rceil$ and $\lfloor m/2\rfloor$, stopping at one or two controls. The subcall sizes are $\lceil m/2\rceil$ and $\lfloor m/2\rfloor+1$, both smaller for $m\ge3$. At most logarithmically many borrowed bits are simultaneously in use, within the m available, and four subcalls per level give polynomial size. The operation is exact on every basis input, which is needed for the trace proof. See also [Barenco et al., section 7](https://arxiv.org/abs/quant-ph/9503016).

### Consequence

Take m at least r, so $m\ge n/3$. The binomial sum is at most $(M+1)^k$ by padding ordered lists with blanks. Thus any sufficient menu must obey

$$
k\log_2(M+1)\ge m-1.
$$

For fixed polynomial menu bounds in n this is $\Omega(n/\log n)$. Together with section 2 it proves the claimed optimal order among polynomial-size menus. The constants can depend on the polynomial. The statement does not say every menu succeeds at this order. Independently, a solver given the source gates can see the zero auxiliary inputs and skip the added toggles. This is precisely the extra evidence that the trace data omit.

## 4. One average with a uniform spectral guarantee

A second construction reaches the same asymptotic order with one repeated operator. It also shows a way of using the constraints that avoids taking any trace in the formulation. The underlying construction is a finite-field small-bias space. See [Alon, Goldreich, Håstad and Peralta](https://doi.org/10.1002/rsa.3240030308) and [Naor and Naor](https://doi.org/10.1137/0222053) for background. The argument needed here follows directly by counting roots.

Take a binary field of size $Q=2^d\ge\max(8n,n^2)$. One uniform construction takes the smallest power-of-two d meeting this bound. Then $Q\le\max(8n,n^2)^2$, so even $Q^2$ is polynomial. Starting over the binary field with trace-one element $c=1$, repeatedly adjoin a root u of $u^2+u=c$ and replace c by cu. This doubles the extension degree. There is no root in the old field because the absolute trace of $z^2+z$ is zero. The conjugate of u is $u+1$, so the relative trace of cu is c and its absolute trace is one. Tower multiplication reduces to constantly many half-size multiplications per level. See [Artin–Schreier towers](https://cs.uwaterloo.ca/~eschost/publications/artin.pdf).

For each ordered pair of field elements a, b form the mask

$$
s(a,b)_j=\langle b,a^j\rangle_{\rm bits},\qquad 0\le j<n,
$$

using the binary dot product in the chosen basis and $a^0=1$. Keep multiplicities. Form

$$
K_t=Q^{-2}\sum_{a,b} C_t(s(a,b)).
$$

On $A_t|x\rangle$ its eigenvalue is the fraction of a for which $\sum_j x_j a^j=0$. Averaging over b gives exactly that zero test. The zero string has eigenvalue one. For any other string the nonzero polynomial has at most $n-1$ roots. Consequently, in positive semidefinite order,

$$
\rho_t\preceq K_t\preceq \rho_t+\epsilon(I-\rho_t),\qquad
\epsilon=(n-1)/Q\le\min(1/8,1/n).
$$

The multiplicities, masks and scalar normalization are all generated with polynomially many bit operations. This conclusion uses no hypothesis on the circuit between preparation and measurement.

### Spectral decision with constant separation

Write $E_t=(I-F_t)/2$ for the full pulled-back acceptance projector. Let $\lambda$ be the largest eigenvalue of $E_tK_tE_t$. The matrix of rank at most one $E_t\rho_t E_t$ has largest eigenvalue p, including zero if p is zero. Sandwiching the two semidefinite inequalities yields

$$
p\le\lambda\le \epsilon+(1-\epsilon)p .
$$

Thus NO implies $\lambda\le5/12$ and YES implies $\lambda\ge2/3$. An additive estimate within $1/12$ decides by comparison with $13/24$. Equivalently the largest eigenvalue is the maximum average check value among unit vectors that would certainly yield output one. The actual prepared state need not be one of those vectors.

The matrix acts on dimension $2^n$. Even this structured largest-eigenvalue test contains arbitrary promised circuit acceptance by the construction just given. The constant separation handles numerical tolerance. It supplies no bound on how to find the maximum classically. The full projector assumption matters here. If fresh wires have already been compressed out, one must restore them or use the positive square root of the compressed effect on both sides.

### Trace decision at optimal order

Choose k minimally with $\max(2,n)^k\ge 2^{n+3}$. The bound $\epsilon\le1/\max(2,n)$ holds also for $n=1$. In the same eigenbasis the trace norm satisfies

$$
\|K_t^k-\rho_t\|_1\le (2^n-1)\epsilon^k<1/8 .
$$

Since $\|F_t\|_{op}=1$,

$$
|\operatorname{Tr}(F_tK_t^k)-\mu|<1/8.
$$

The sign decides the promise, with positive meaning NO and negative meaning YES. The order is $O(n/\log n)$ and the menu is polynomial. Repeated squaring gives a short arithmetic expression for the power. It does not establish fast evaluation. Replacing the unnormalized trace by its normalized version divides the signal by $2^n$.

### Why explicit expansion cannot save this calculation

This conclusion holds for **every circuit**. Let $D=2^n$ and let $R=\sum_s a_s C_t(s)$ be any linear combination, with absent coefficients set to zero. Orthogonality and the exact preparation equations give

$$
|Da_s-1|=|\operatorname{Tr}(C_t(s)(R-\rho_t))|\le\|R-\rho_t\|_1 .
$$

If the trace norm error is below one, **every coefficient is nonzero**. For $R=K_t^k$ they all lie within $1/(8D)$ of $1/D$. Even after collecting all equal checks the resulting expansion has exactly D entries. This conclusion concerns trace-norm approximation. A bound for the particular signed observable alone may require less.

There is a related cost bound even without a trace-norm target. If R has only M nonzero terms and has eigenvalue one on the prepared state then $\sum_s a_s=1$. Some coefficient has magnitude at least $1/M$, so $\|R-\rho_t\|_1\ge D/M-1$. An operator can pass the spectral test above and still be an extremely poor substitute inside a trace against an arbitrary observable.

## 5. Implications for the proof project

The original approach asked whether gates could supply the right global relationships. They do supply a complete set, with robust separation of the prepared state from its orthogonal complement. The main cost is evaluating how that state meets the measurement.

Three possible inferences can now be set aside. A short operator description need not be cheap to evaluate. A bounded number of transported parity factors per trace is insufficient in the stated model, even with all the exact data at that order. Finally, obtaining a uniformly accurate state in trace norm by explicitly expanding transported parities has exponentially many terms, even when the circuit is easy.

The spectral formulation keeps the equations together and has constant tolerance. Its significance is to separate the geometry from the cost of computation. A general efficient procedure for the spectral threshold on the constructed matrices would itself decide the original problem. Rephrasing that step as an eigenvalue calculation does not discharge it.

## Verification

Run `OPENBLAS_NUM_THREADS=1 python verify_preparation.py` with NumPy. The script checks 32 seeded small circuits, the finite-field eigenvalues and exact tail bounds for n from 1 through 8, the full spectral and trace inequalities, and every symmetric binary matrix for m from 1 through 4. A separate dense calculation starts with a coherent source of probability 1/4 and checks selected words on opposite extensions with probabilities 1/4 and 3/4. The borrowed-wire construction is checked on every basis input for one through eight controls, and the spectral threshold and parity coefficient bounds are checked on the small circuits. The finite checks are implementation diagnostics. The all-size statements and simultaneous agreement for arbitrary trace words follow from the arguments above.
