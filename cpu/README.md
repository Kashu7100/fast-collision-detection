# Signed Transport on the CPU

`FastCollisionCPU` implements the synchronous self-collision calls in [fast_collision.h](../include/fast_collision.h). At each pose it returns up to four in-radius triangles per vertex (VT) and up to four in-radius edges with larger original IDs per edge (EE). It uses the shared C++17 `CollisionMesh` and exports its edge numbering.

## Build and test

Run from the repository root with CMake 3.16 or newer and a C++17 compiler.

```sh
cmake -S cpu -B .build/cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build .build/cpu --config Release --parallel
(cd .build/cpu && ctest -C Release --output-on-failure)
.build/cpu/test_signed_transport --suite
python3 -B python/test_signed_transport.py
```

For a multi-configuration generator, run the suite executable under `.build/cpu/Release/`. The Python test needs NumPy. CTest covers degeneracies in both projection formulas, the C interface, a cut strip with permuted IDs and mixed diagonals, and a vertex with hundreds of incident edges. The longer `--suite` run imports [the shared scenes](../bench/scenes.hpp) and [the CPU oracle](../cuda/bench/oracle.hpp) directly. It checks every pose against both Top-4 and critical tie groups, rejects duplicates and excess results, and prints the largest ratio of output pairs to all admissible pairs for each trajectory. Only a host C++ compiler is needed.

## Use

With `python/` on the Python module path, pass the initial positions and zero-based triangle indices once. Each call takes fresh XYZ coordinates in the original vertex order.

```python
from fast_collision import CollisionDetector

detector = CollisionDetector(rest, faces, backend="signed-transport", query_radius=0.0075)
try:
    vt, ee, _ = detector.detect(positions)
    edge_vertices = detector.edges
finally:
    detector.close()
```

C and C++ callers can use `add_subdirectory(cpu)` and link the `FastCollisionCPU` target. It provides the same C symbols as the other detector libraries. Link one provider per executable. Use `fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, radius, &config)` and `fcd_create` as usual. Query capacities before allocating outputs. With explicit caps, `fcd_get_found_counts` reports the totals before truncation. `gpu_ms` is zero.

One detector owns all scratch memory. Serialize calls on that detector. Recreate it when connectivity changes, including a new tear. Disconnected panels and existing cuts use their actual triangle indices. A teleport requires no reset. The only supported operation is current-pose self-collision. Directed queries, backend switching across libraries, stride controls, continuous collision and response are outside this backend.

## How the bounds work

The rest pose gives a fixed order by component and Hilbert key. This order groups nearby labels for reuse without constraining where the material may move. Each call rebuilds coordinate minima and maxima from the **current** vertices. A leaf contains at most 16 features. Two further levels group up to 32 entries each. No previous contacts or motion model enter a query.

For query box $Q$ and target box $B$, let $g_i = \max(0,B_i^- - Q_i^+,Q_i^- - B_i^+)$. For any points $q\in Q,b\in B$, $|q_i-b_i|\ge g_i$. Summing the squared inequalities gives a lower bound $\sum_i g_i^2$ on every squared feature distance. A parent contains all its children, so the same test excludes a whole group. The fourth smallest admitted distance can only decrease. Using its previous value until a group of four projections finishes can admit extra work and cannot discard a closer feature in real arithmetic.

At the two upper levels, each axis stores two cumulative sets, one for interval starts and one for ends. A group has at most 32 labels, so each set fits in a single 32-bit word. For target intervals $[l_j,h_j]$ and a monotone address $f$ with 256 values, write

$$
L(k)=\{j:f(l_j)\le k\},\qquad H(k)=\{j:f(h_j)\ge k\}.
$$

An interval intersecting $[a,b]$ belongs to $L(f(b))\cap H(f(a))$. This follows by applying $f$ to $l_j\le b$ and $h_j\ge a$. Coincident addresses thus admit extra labels safely. Deposit each endpoint once and accumulate the sets in opposite directions. A query intersects six words for the three axes of the radius-expanded box. The same suffix calculation on original edge IDs is fixed at construction. At the leaf, apply the strict edge-ID test and the Euclidean bound before projecting individual features.

The same signed gaps test the shorter crease radius. Precomputed incidence masks exclude shared vertices and mark the full one-ring neighbourhood. On meshes that exceed the linear mask storage limit the backend uses the full adjacency lists directly. Final projections use double precision on float inputs and retain float squared distances. The float bounds have a small outward margin. The reference checks cover the tested inputs, with no exact-arithmetic guarantee at every floating-point threshold. Pair order and the choice among tied labels can differ.

The arrays use linear storage in mesh size. Each group allocates six endpoint tables and one order table of 256 four-byte words plus six floats. The first groups cover 512 labels each, and their parents cover 16,384. With bounded vertex degree, the fixed-size tests and incidence masks take constant work per visited group or label. An unusually high degree can require scanning a full adjacency list instead. If every bound overlaps, the detector can inspect every vertex–triangle and edge–edge combination.
