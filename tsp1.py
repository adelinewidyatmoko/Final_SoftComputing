import random
import math

# Daftar node
nodes = ["A","B","C","D","E","F","G","H"]

# Matriks jarak (dari soalmu)
dist = {
("A","A"):0,("A","B"):3.4,("A","C"):4.7,("A","D"):3.2,("A","E"):3.4,("A","F"):3.7,("A","G"):3.4,("A","H"):2.9,
("B","A"):3.9,("B","B"):0,("B","C"):3.2,("B","D"):9.1,("B","E"):5.0,("B","F"):7.1,("B","G"):7.0,("B","H"):5.9,
("C","A"):4.9,("C","B"):4.1,("C","C"):0,("C","D"):3.0,("C","E"):3.5,("C","F"):5.7,("C","G"):7.8,("C","H"):7.4,
("D","A"):3.6,("D","B"):3.7,("D","C"):3.1,("D","D"):0,("D","E"):2.1,("D","F"):4.3,("D","G"):5.3,("D","H"):6.1,
("E","A"):3.1,("E","B"):3.9,("E","C"):4.3,("E","D"):1.2,("E","E"):0,("E","F"):4.0,("E","G"):4.8,("E","H"):5.5,
("F","A"):5.3,("F","B"):8.7,("F","C"):9.1,("F","D"):6.0,("F","E"):4.6,("F","F"):0,("F","G"):2.4,("F","H"):4.7,
("G","A"):2.9,("G","B"):6.2,("G","C"):6.7,("G","D"):3.5,("G","E"):3.3,("G","F"):2.2,("G","G"):0,("G","H"):3.0,
("H","A"):3.1,("H","B"):5.7,("H","C"):7.8,("H","D"):7.1,("H","E"):5.4,("H","F"):4.1,("H","G"):2.7,("H","H"):0,
}

# Fungsi hitung jarak
def total_distance(route):
    return sum(dist[(route[i], route[i+1])] for i in range(len(route)-1))

# Fungsi swap (neighbor)
def swap(route):
    new_route = route[:]
    i, j = random.sample(range(1, len(route)-1), 2)
    new_route[i], new_route[j] = new_route[j], new_route[i]
    return new_route, route[i], route[j]

# Simulated Annealing
def simulated_annealing():
    # Initial solution
    current = ["A"] + random.sample(nodes[1:], len(nodes)-1) + ["A"]
    best = current[:]

    T = 10
    alpha = 0.9
    iterasi = 1

    print("Rute awal:", " → ".join(current), "(", total_distance(current), ")")
    print("-"*60)

    while T > 1:
        # lakukan beberapa iterasi di temperatur yang sama
        for _ in range(3):   # inner loop 
            new_route, a, b = swap(current)

            d_current = total_distance(current)
            d_new = total_distance(new_route)
            delta = d_new - d_current

            print(f"Iterasi {iterasi}")
            print(f"Tukar posisi {a} dengan {b}")
            print(" → ".join(new_route), f"({round(d_new,2)})")

            if delta < 0:
                print(f"Δ = {round(delta,2)} (lebih baik) (diterima)")
                current = new_route
            else:
                prob = math.exp(-delta / T)
                rand = random.random()

                print(f"Δ = +{round(delta,2)} (lebih buruk)")
                print(f"P = {round(prob,2)}")

                if rand < prob:
                    print("(diterima)")
                    current = new_route
                else:
                    print("(ditolak)")

            if total_distance(current) < total_distance(best):
                best = current[:]

            print()
            iterasi += 1

        # turunkan temperatur
        T *= alpha

    print("="*60)
    print("Rute terbaik:", " → ".join(best))
    print("Total jarak:", round(total_distance(best),2))


# Jalankan
simulated_annealing()