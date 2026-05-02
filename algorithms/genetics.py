
import pandas as pd
import math
import random
import json
import datetime
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_FILE          = "../rs_surabaya_practice.csv"
POPULATION_SIZE    = 150
GENERATIONS        = 500      # termination condition: max generations
ELITE_SIZE         = 8
MUTATION_SWAP      = 0.15     # base swap mutation probability
MUTATION_INVERSION = 0.08     # base inversion mutation probability
TOURNAMENT_K       = 4
PRIORITY_PENALTY   = 200.0    # km penalty per priority-order violation
RANDOM_SEED        = 42
STAGNATION_WINDOW  = 50       # gens with no improvement before boosting mutation
MAX_MUTATION_SWAP  = 0.40
MAX_MUTATION_INV   = 0.25

OUT_CSV  = "routes_output.csv"
OUT_PLOT = "convergence.png"
OUT_LOG  = "run_log.json"
# ─────────────────────────────────────────────────────────────

CLASS_PRIORITY = {"A": 1, "B": 2, "C": 3, "D": 4}

#  UTILITIES — distance & territory

def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (WGS-84)."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def build_dist_matrix(indices, hospitals, depot_lat, depot_lon):
    """(n+1)×(n+1) matrix: row/col 0 = depot, 1..n = hospitals."""
    pts = [(depot_lat, depot_lon)] + [
        (hospitals.loc[i, "latitude"], hospitals.loc[i, "longitude"])
        for i in indices
    ]
    n = len(pts)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
            D[i][j] = D[j][i] = d
    return D


def assign_territories(hospitals, suppliers):
    """assign each hospital to its nearest supplier."""
    territories = defaultdict(list)
    sup_coords = [(r["name"], r["latitude"], r["longitude"])
                  for _, r in suppliers.iterrows()]
    for idx, h in hospitals.iterrows():
        nearest = min(sup_coords,
                      key=lambda s: haversine(h["latitude"], h["longitude"], s[1], s[2]))[0]
        territories[nearest].append(idx)
    return dict(territories)

#  NEAREST-NEIGHBOUR BASELINE (benchmark to compare GA improvement)

def nearest_neighbour_route(indices, hospitals, depot_lat, depot_lon):
    """Greedy NN heuristic — baseline distance before running GA."""
    D = build_dist_matrix(indices, hospitals, depot_lat, depot_lon)
    unvisited = set(range(len(indices)))
    perm, pos = [], 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: D[pos][j + 1])
        perm.append(nxt)
        pos = nxt + 1
        unvisited.remove(nxt)
    dist = route_distance(perm, D)
    return perm, dist, D

#  ── STEP 2: FITNESS EVALUATION

def route_distance(perm, D):
    """Total km: depot → hospitals in perm order → depot."""
    dist = D[0][perm[0] + 1]
    for k in range(len(perm) - 1):
        dist += D[perm[k] + 1][perm[k + 1] + 1]
    dist += D[perm[-1] + 1][0]
    return dist


def count_priority_inversions(perm, prios):
    """
    Count pairs (i,j) where i < j but prios[perm[i]] > prios[perm[j]].
    A Class-B hospital visited before a Class-A hospital = 1 inversion.
    """
    p = [prios[j] for j in perm]
    remaining = {1: p.count(1), 2: p.count(2), 3: p.count(3), 4: p.count(4)}
    inversions = 0
    for pri in p:
        remaining[pri] -= 1
        inversions += sum(remaining.get(k, 0) for k in range(1, pri))
    return inversions


def fitness(perm, D, prios):
    """
    FITNESS EVALUATION (flowchart box 2):
    fitness = route_km + priority_inversions × PENALTY
    Lower is better.
    """
    return route_distance(perm, D) + count_priority_inversions(perm, prios) * PRIORITY_PENALTY

#  ── STEP 1: POPULATION INITIALIZATION

def initialize_population(n, prios):
    population = []

    # Seeded half — head-start with valid priority ordering
    groups = defaultdict(list)
    for j in range(n):
        groups[prios[j]].append(j)

    for _ in range(POPULATION_SIZE // 2):
        ind = []
        for cls in [1, 2, 3, 4]:
            chunk = list(groups.get(cls, []))
            random.shuffle(chunk)
            ind.extend(chunk)
        population.append(ind)

    # Random half — diversity
    for _ in range(POPULATION_SIZE - POPULATION_SIZE // 2):
        ind = list(range(n))
        random.shuffle(ind)
        population.append(ind)

    return population

#  ── STEP 3: PARENT SELECTION

def parent_selection(population, fits):
    """
    PARENT SELECTION (flowchart box 3):
    Tournament selection — pick k random individuals, return the fittest.
    Called twice per offspring to get two parents.
    """
    contestants = random.sample(range(len(population)), min(TOURNAMENT_K, len(population)))
    winner = min(contestants, key=lambda i: fits[i])
    return list(population[winner])

#  ── STEP 4: CROSSOVER


def crossover(p1, p2, n):
    """
    CROSSOVER — Order Crossover / OX (flowchart box 4):
    1. Copy a random segment from parent-1 into the child.
    2. Fill remaining positions left-to-right with genes from parent-2
       (preserving their relative order, skipping already-placed genes).
    Guarantees the offspring is a valid permutation.
    """
    a = random.randint(0, n - 2)
    b = random.randint(a + 1, n - 1)
    child = [None] * n
    child[a : b + 1] = p1[a : b + 1]
    fill = [g for g in p2 if g not in child[a : b + 1]]
    ptr = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[ptr]
            ptr += 1
    return child

#  ── STEP 5: MUTATION

def mutation(child, n, mut_swap, mut_inv):
    """
    MUTATION (flowchart box 5):
    Two independent mutation operators applied with adaptive probabilities:
    - Swap mutation    : swap two random positions
    - Inversion mutation: reverse a random sub-segment
    Rates scale up (adaptive) when population stagnates.
    """
    # Swap mutation
    if random.random() < mut_swap:
        i, j = random.randint(0, n - 1), random.randint(0, n - 1)
        child[i], child[j] = child[j], child[i]

    # Inversion mutation
    if random.random() < mut_inv and n > 2:
        a, b = sorted(random.sample(range(n), 2))
        child[a : b + 1] = child[a : b + 1][::-1]

    return child

#  ── STEP 6: NEW GENERATION FORMATION

def new_generation(population, fits, n, mut_swap, mut_inv):
    """
    NEW GENERATION FORMATION (flowchart box 6):
    1. Elitism — carry the top ELITE_SIZE individuals unchanged.
    2. Fill remainder via parent selection → crossover → mutation.
    Returns the full next-generation population.
    """
    sorted_idx = sorted(range(len(population)), key=lambda i: fits[i])
    next_gen = [list(population[sorted_idx[i]]) for i in range(ELITE_SIZE)]

    while len(next_gen) < POPULATION_SIZE:
        p1 = parent_selection(population, fits)   # Step 3
        p2 = parent_selection(population, fits)   # Step 3
        child = crossover(p1, p2, n)              # Step 4
        child = mutation(child, n, mut_swap, mut_inv)  # Step 5
        next_gen.append(child)

    return next_gen

#  ── STEP 7: TERMINATION CHECK

def termination_check(generation):
    """
    TERMINATION CHECK (flowchart diamond):
    Returns True  (Yes → go to Output) when max generations reached.
    Returns False (No  → loop back to Fitness Evaluation) otherwise.
    """
    return generation >= GENERATIONS

#  MAIN GA LOOP — ties all flowchart steps together

def run_ga(indices, hospitals, depot_lat, depot_lon, supplier_name):
    """
    Executes the complete GA flowchart for one supplier's territory:

      START
        → [1] Population Initialization
        → [2] Fitness Evaluation  ←──────────────────────┐
        → [3] Parent Selection                            │ No (not done)
        → [4] Crossover                                   │
        → [5] Mutation                                    │
        → [6] New Generation Formation                    │
        → [7] Termination Check ──── Yes (done) ──────────┘
        → [8] Output Best Solution
      END
    """
    random.seed(RANDOM_SEED)
    n = len(indices)

    # Precompute distance matrix (used in every fitness call)
    D = build_dist_matrix(indices, hospitals, depot_lat, depot_lon)
    prios = [CLASS_PRIORITY.get(hospitals.loc[i, "kelas"], 4) for i in indices]

    print(f"\n{'─'*62}")
    print(f"  GA ▶  {supplier_name}  ({n} hospitals)")
    print(f"  Pop={POPULATION_SIZE}  Gens={GENERATIONS}  Elite={ELITE_SIZE}  Penalty={PRIORITY_PENALTY}")
    print(f"{'─'*62}")

    # ── [1] POPULATION INITIALIZATION 
    population = initialize_population(n, prios)

    # ── [2] FITNESS EVALUATION (initial) 
    fits = [fitness(ind, D, prios) for ind in population]
    best_fit  = min(fits)
    best_perm = list(population[fits.index(best_fit)])
    history   = [best_fit]
    stagnation = 0

    print(f"  Gen   0 | fitness={best_fit:.2f}")

    generation = 0

    # ── MAIN LOOP: steps 3-7 repeat until termination 
    while True:
        generation += 1

        # ── [7] TERMINATION CHECK 
        # Checked at the START of each loop iteration to mirror the flowchart
        # (after New Generation Formation, check if done)
        # We place it here so we don't run operators after the final gen.
        if termination_check(generation - 1):
            # Yes → exit loop → Output Best Solution
            break

        # Adaptive mutation rates: scale up when stagnating
        scale   = 1 + stagnation / STAGNATION_WINDOW
        mut_swap = min(MUTATION_SWAP * scale, MAX_MUTATION_SWAP)
        mut_inv  = min(MUTATION_INVERSION * scale, MAX_MUTATION_INV)

        # ── [3][4][5][6] PARENT SELECTION → CROSSOVER → MUTATION → NEW GEN
        population = new_generation(population, fits, n, mut_swap, mut_inv)

        # ── [2] FITNESS EVALUATION (new generation)
        fits     = [fitness(ind, D, prios) for ind in population]
        gen_best = min(fits)

        # Track best solution found so far
        if gen_best < best_fit:
            best_fit   = gen_best
            best_perm  = list(population[fits.index(gen_best)])
            stagnation = 0
        else:
            stagnation += 1

        history.append(best_fit)

        if generation % 100 == 0:
            d   = route_distance(best_perm, D)
            inv = count_priority_inversions(best_perm, prios)
            print(f"  Gen {generation:4d} | fitness={best_fit:.2f} | "
                  f"dist={d:.2f} km | inv={inv} | "
                  f"mut_swap={mut_swap:.2f} | stag={stagnation}")

    # ── [8] OUTPUT BEST SOLUTION 
    return best_perm, best_fit, D, prios, history

#  REPORTING

def print_route(perm, indices, hospitals, D, prios, name, depot_lat, depot_lon):
    print(f"\n{'='*72}")
    print(f"  FINAL ROUTE — {name}")
    print(f"  Depot  : ({depot_lat:.5f}, {depot_lon:.5f})")
    print(f"{'─'*72}")
    print(f"  {'No':>3}  Kelas  {'Hospital Name':<48}  {'Leg km':>7}")
    print(f"{'─'*72}")

    prev_lat, prev_lon = depot_lat, depot_lon
    total = 0.0
    for step, j in enumerate(perm, 1):
        idx = indices[j]
        h   = hospitals.loc[idx]
        d   = haversine(prev_lat, prev_lon, h["latitude"], h["longitude"])
        total += d
        print(f"  {step:3d}  [{h['kelas']}]    {str(h['name'])[:47]:<48}  {d:6.2f}")
        prev_lat, prev_lon = h["latitude"], h["longitude"]

    d_return = haversine(prev_lat, prev_lon, depot_lat, depot_lon)
    total   += d_return

    print(f"{'─'*72}")
    print(f"  Return to depot{'':<53}  {d_return:6.2f}")
    print(f"{'─'*72}")

    inv     = count_priority_inversions(perm, prios)
    cls_cnt = {}
    for j in perm:
        k = CLASS_PRIORITY.get(hospitals.loc[indices[j], "kelas"], 4)
        cls_cnt[k] = cls_cnt.get(k, 0) + 1

    print(f"  Total distance      : {total:.2f} km")
    print(f"  Hospitals visited   : {len(perm)}")
    print(f"  Class breakdown     : "
          f"A:{cls_cnt.get(1,0)}  B:{cls_cnt.get(2,0)}  "
          f"C:{cls_cnt.get(3,0)}  D:{cls_cnt.get(4,0)}")
    status = ("✓ ZERO VIOLATIONS — priority fully respected"
              if inv == 0 else f"⚠  {inv} violation(s)")
    print(f"  Priority violations : {status}")
    print(f"{'='*72}")


def save_routes_csv(results, hospitals, out_path=OUT_CSV):
    rows = []
    for sname, res in results.items():
        prev_lat, prev_lon = res["lat"], res["lon"]
        cum = 0.0
        for step, j in enumerate(res["perm"], 1):
            idx = res["indices"][j]
            h   = hospitals.loc[idx]
            leg = haversine(prev_lat, prev_lon, h["latitude"], h["longitude"])
            cum += leg
            rows.append({
                "supplier":      sname,
                "step":          step,
                "hospital_id":   idx,
                "name":          h["name"],
                "kelas":         h["kelas"],
                "latitude":      h["latitude"],
                "longitude":     h["longitude"],
                "leg_km":        round(leg, 4),
                "cumulative_km": round(cum, 4),
            })
            prev_lat, prev_lon = h["latitude"], h["longitude"]
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Routes CSV saved    → {out_path}")


def plot_convergence(histories, out_path=OUT_PLOT):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, hist in histories.items():
        ax.plot(hist, label=name, linewidth=1.5)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness (km + priority penalty)")
    ax.set_title("GA convergence — hospital supply routing, Surabaya")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Convergence plot    → {out_path}")


def save_run_log(results, hospitals, nn_baselines, out_path=OUT_LOG):
    log = {
        "timestamp": datetime.datetime.now().isoformat(),
        "config": {
            "POPULATION_SIZE":    POPULATION_SIZE,
            "GENERATIONS":        GENERATIONS,
            "ELITE_SIZE":         ELITE_SIZE,
            "MUTATION_SWAP":      MUTATION_SWAP,
            "MUTATION_INVERSION": MUTATION_INVERSION,
            "TOURNAMENT_K":       TOURNAMENT_K,
            "PRIORITY_PENALTY":   PRIORITY_PENALTY,
            "RANDOM_SEED":        RANDOM_SEED,
        },
        "results": {},
    }
    for name, res in results.items():
        ga_dist = route_distance(res["perm"], res["D"])
        nn_dist = nn_baselines.get(name)
        log["results"][name] = {
            "hospitals":           len(res["perm"]),
            "ga_distance_km":      round(ga_dist, 3),
            "nn_baseline_km":      round(nn_dist, 3) if nn_dist else None,
            "improvement_pct":     round((nn_dist - ga_dist) / nn_dist * 100, 2) if nn_dist else None,
            "priority_violations": count_priority_inversions(res["perm"], res["prios"]),
        }
    with open(out_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  Run log saved       → {out_path}")


def main():
    """
    Orchestrates the full GA flowchart for all suppliers:
      START → [for each supplier territory] run_ga() → save outputs → END
    """
    print("\n" + "=" * 72)
    print("  HOSPITAL SUPPLY ROUTING — GENETIC ALGORITHM")
    print("  Surabaya, East Java, Indonesia")
    print("  Flowchart: Init → Fitness → Select → Crossover → Mutate → NewGen → Check")
    print("=" * 72)

    df = pd.read_csv(DATA_FILE)
    hospitals = (
        df[df["amenity"] == "hospital"]
        .drop_duplicates(subset=["latitude", "longitude"])
        .reset_index(drop=True)
    )
    suppliers = df[df["amenity"] == "supplier"].reset_index(drop=True)

    print(f"\n  Hospitals : {len(hospitals)}")
    print(f"  Suppliers : {len(suppliers)}")

    territories = assign_territories(hospitals, suppliers)
    print("\n  Territory assignment:")
    for sname, idx_list in territories.items():
        cc = hospitals.loc[idx_list, "kelas"].value_counts().to_dict()
        print(f"    {sname}: {len(idx_list)} hospitals | {cc}")

    print("\n  Computing nearest-neighbour baselines …")
    nn_baselines = {}
    for _, sup in suppliers.iterrows():
        sname    = sup["name"]
        idx_list = territories.get(sname, [])
        if not idx_list:
            continue
        _, nn_dist, _ = nearest_neighbour_route(idx_list, hospitals,
                                                 sup["latitude"], sup["longitude"])
        nn_baselines[sname] = nn_dist
        print(f"    {sname}: {nn_dist:.2f} km")

    results:   dict = {}
    histories: dict = {}

    for _, sup in suppliers.iterrows():
        sname    = sup["name"]
        slat     = sup["latitude"]
        slon     = sup["longitude"]
        idx_list = territories.get(sname, [])
        if not idx_list:
            print(f"\n  ⚠  No hospitals assigned to {sname}.")
            continue

        perm, best_fit, D, prios, history = run_ga(
            idx_list, hospitals, slat, slon, sname
        )
        results[sname]   = {"perm": perm, "indices": idx_list,
                             "D": D, "prios": prios, "lat": slat, "lon": slon}
        histories[sname] = history

    print("\n\n" + "#" * 72)
    print("  OUTPUT BEST SOLUTION")
    print("#" * 72)
    for sname, res in results.items():
        print_route(res["perm"], res["indices"], hospitals,
                    res["D"], res["prios"],
                    sname, res["lat"], res["lon"])

    print("\n  SUMMARY")
    print("  " + "─" * 60)
    for sname, res in results.items():
        ga_dist = route_distance(res["perm"], res["D"])
        inv     = count_priority_inversions(res["perm"], res["prios"])
        nn_dist = nn_baselines.get(sname)
        print(f"  {sname}")
        print(f"    GA dist    : {ga_dist:.2f} km  |  Violations: {inv}")
        if nn_dist:
            print(f"    NN baseline: {nn_dist:.2f} km  |  Improvement: "
                  f"{(nn_dist - ga_dist) / nn_dist * 100:.1f}%")

    print("\n  Saving outputs …")
    save_routes_csv(results, hospitals)
    plot_convergence(histories)
    save_run_log(results, hospitals, nn_baselines)
    print("\n  Done — END\n")


if __name__ == "__main__":
    main()