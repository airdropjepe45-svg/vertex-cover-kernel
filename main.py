"""Exact minimum vertex cover for batches of graphs up to 40 vertices.

A minimum vertex cover is the complement of a maximum independent set, and
a maximum independent set of a graph is a maximum clique of its complement.
Each graph is first shrunk by the safe isolated-vertex and leaf rules, then
split into connected components. A bipartite component is answered exactly
by a maximum matching (Koenig's theorem); any other component goes to a
bitmask branch-and-bound clique search on the complement, pruned by a greedy
colouring in which only the colour classes that can still beat the incumbent
are kept. Vertices are Python integers throughout, so neighbourhoods,
candidate sets and colour classes are single machine-word style operations.
"""

import os

INDEX = {1 << i: i for i in range(40)}


def clique_size(adj, complement, candidates):
    """Maximum clique of the complement graph, restricted to candidates.

    ``adj`` is the original graph: the vertices that may share a colour in
    the complement are exactly a vertex's original neighbours, which makes
    the colouring loop one integer AND per vertex.
    """
    # Incumbent: repeatedly take a vertex of fewest original neighbours left.
    rest = candidates
    best = 0
    while rest:
        scan = rest
        chosen = 0
        fewest = 99
        while scan:
            bit = scan & -scan
            vertex = INDEX[bit]
            scan ^= bit
            degree = (adj[vertex] & rest).bit_count()
            if degree < fewest:
                fewest = degree
                chosen = vertex
        best += 1
        rest &= complement[chosen]

    def expand(depth, pool):
        nonlocal best
        limit = best - depth
        if pool.bit_count() <= limit:
            return
        # Greedy colouring of the complement. Classes up to the limit can
        # never lead past the incumbent, so only later classes are stored,
        # each vertex packed with its colour.
        stored = []
        append = stored.append
        remaining = pool
        colour = 0
        while remaining:
            colour += 1
            available = remaining
            if colour > limit:
                tag = colour << 6
                while available:
                    bit = available & -available
                    vertex = INDEX[bit]
                    append(tag | vertex)
                    remaining ^= bit
                    available &= adj[vertex]
            else:
                while available:
                    bit = available & -available
                    vertex = INDEX[bit]
                    remaining ^= bit
                    available &= adj[vertex]
        # Branch from the highest colour down, dropping each vertex from
        # the pool once its branch has been tried.
        for packed in reversed(stored):
            if depth + (packed >> 6) <= best:
                return
            vertex = packed & 63
            pool &= ~(1 << vertex)
            smaller = pool & complement[vertex]
            if smaller:
                expand(depth + 1, smaller)
            elif depth + 1 > best:
                best = depth + 1

    expand(0, candidates)
    return best


def matching_size(adj, left, component):
    """Maximum bipartite matching by augmenting paths from the left side."""
    matched = {}

    def augment(vertex, seen):
        scan = adj[vertex] & component
        while scan:
            bit = scan & -scan
            other = INDEX[bit]
            scan ^= bit
            if other in seen:
                continue
            seen.add(other)
            if other not in matched or augment(matched[other], seen):
                matched[other] = vertex
                return True
        return False

    size = 0
    scan = left
    while scan:
        bit = scan & -scan
        scan ^= bit
        if augment(INDEX[bit], set()):
            size += 1
    return size


def independent_size(count, adj):
    """Size of a maximum independent set of one graph."""
    full = (1 << count) - 1
    complement = [full ^ adj[i] ^ (1 << i) for i in range(count)]
    pool = full
    taken = 0
    # An isolated vertex is always in some maximum independent set, and so
    # is a leaf (taking it only excludes its single neighbour). Peel both
    # until neither remains; trees and decorated cores shrink a long way.
    while True:
        scan = pool
        moved = False
        while scan:
            bit = scan & -scan
            vertex = INDEX[bit]
            scan ^= bit
            if not pool & bit:
                continue
            neighbours = adj[vertex] & pool
            if neighbours.bit_count() <= 1:
                taken += 1
                pool &= ~(bit | neighbours)
                moved = True
        if not moved:
            break
    if not pool:
        return taken

    total = taken
    while pool:
        # One breadth-first walk finds the component and two-colours it
        # layer by layer. An edge inside one layer is the only way
        # bipartiteness can fail in such a walk.
        seed = pool & -pool
        component = seed
        side = seed
        frontier = seed
        even = True
        bipartite = True
        while frontier:
            reached = 0
            scan = frontier
            while scan:
                bit = scan & -scan
                scan ^= bit
                reached |= adj[INDEX[bit]]
            reached &= pool
            if reached & frontier:
                bipartite = False
            frontier = reached & ~component
            even = not even
            if even:
                side |= frontier
            component |= frontier
        pool &= ~component
        if bipartite:
            scan = side
            while scan:
                bit = scan & -scan
                scan ^= bit
                if adj[INDEX[bit]] & side:
                    bipartite = False
                    break
        if bipartite:
            # Koenig: minimum cover = maximum matching, so the independent
            # set is what the matching leaves over.
            total += component.bit_count() - matching_size(adj, side, component)
        else:
            total += clique_size(adj, complement, component)
    return total


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = [entry for entry in os.listdir(input_dir) if entry.endswith(".in")][0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    position = 1
    answers = []
    for _ in range(numbers[0]):
        count, lines = numbers[position], numbers[position + 1]
        position += 2
        adj = [0] * count
        for _ in range(lines):
            u, v = numbers[position], numbers[position + 1]
            position += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(count - independent_size(count, adj)))
    with open(os.path.join(output_dir, name[:-3] + ".out"), "w") as handle:
        handle.write("\n".join(answers) + "\n")


main()
