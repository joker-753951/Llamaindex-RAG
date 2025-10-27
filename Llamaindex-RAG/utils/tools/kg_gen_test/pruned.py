import collections
import heapq
from PrunedState import State
import time

P = set([])
Q = []
D = set([])
best = float("infinity")
def read_graph_from_file(file_path):
    graph = {}
    with open(file_path, 'r') as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) == 3:
                node1, edge_id, node2 = parts
                node1, node2, edge_id = int(node1), int(node2), int(edge_id)
                if node1 not in graph:
                    graph[node1] = {}
                if node2 not in graph:
                    graph[node2] = {}
                graph[node1][node2] = 1
                graph[node2][node1] = 1
    return graph


def read_txt_to_array(file_path: str):
    """
    Read a text file and convert it to a two-dimensional integer array.

    Parameters:
    file_path: The path of the file to be read.

    Returns:
    A two-dimensional integer array.
    """
    array = []
    with open(file_path, 'r') as file:
        for line in file:
            row = list(map(float, line.strip().split('\t')))
            array.append(row)
    return array


def read_queries_from_fold(datapath:str, q_num:int, g_num:int):
    querypath = datapath + "/query/" + "query_" + str(q_num) + "_" + str(g_num) + "/"
    queryset = []
    for i in range(q_num):
        queryset.append(read_txt_to_array(querypath+str(q_num)+"_"+str(g_num)+"_"+str(i)+".txt"))
    return queryset

def shortest_path(graph, start, end):
    queue = collections.deque([(start, [start])])
    visited = set()
    visited.add(start)

    while queue:
        current, path = queue.popleft()
        if current == end:
            return len(path) - 1, set([(path[i], 1, path[i+1]) for i in range(len(path)-1)])

        for neighbor in graph[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return float('inf'), set([]) 

def getSP(G:dict,v:int, Vset:list):
    min_size = float("infinity")
    min_set = set([])
    for end in Vset:
        PL, PS = shortest_path(G, v, end)
        if PL < min_size:
            min_size = PL
            min_set = PS
    return PS

def find(parent, i):
    if parent[i] == i:
        return i
    return find(parent, parent[i])

def union(parent, rank, x, y):
    xroot = find(parent, x)
    yroot = find(parent, y)

    if rank[xroot] < rank[yroot]:
        parent[xroot] = yroot
    elif rank[xroot] > rank[yroot]:
        parent[yroot] = xroot
    else:
        parent[xroot] = yroot
        rank[yroot] += 1

def MST(E:list):
    result = []
    i, e = 0, 0 

    E = sorted(E, key=lambda item: item[1])

    max_node = max(max(edge[0], edge[2]) for edge in E)
    parent = [i for i in range(max_node + 1)]
    rank = [0] * (max_node + 1)

    while e < max_node - 1 and i < len(E):
        u, w, v = E[i]
        i = i + 1
        x = find(parent, u)
        y = find(parent, v)

        if x != y:
            e = e + 1
            result.append([u, w, v])
            union(parent, rank, x, y)
    return len(result)

def update(P, Q, D, best, state, cost):
    for d in D:
        if d.v == state[0] and d.X == state[1]:
            return
    if cost >= best:
        return
    if state[1] == P:
        best = min([best, cost])
        return


def PrunedDP(G: dict, query: list, S: dict):
    t1 = time.time()
    P = set(range(len(query)))
    Q = []
    D = set([])
    best = float("infinity")
    for v in G:
        if v in S:
            heapq.heappush(Q, (State(v, {S[v]}, 0), 0))
        else:
            heapq.heappush(Q, (State(v, set([]), 0), 0))
    Lnode = len(Q)
    print(Lnode)
    T = []
    t4 = time.time()
    while Q:
        t2 = time.time()
        if Lnode - len(Q) > 0 and (Lnode - len(Q))%10 == 0:
            T.append(time.time()-t4)
            print("Total time:",sum(T)/(len(T)*10)*Lnode)
        if t2 - t1 > 60:
            return t2 - t1, best
        SvX, cost = heapq.heappop(Q)
        if SvX.X == P:
            return cost
        D = D | {SvX}
        X_ = P - SvX.X
        T_vX = set([])
        for p in P:
            T_vX = T_vX | getSP(G.copy(), SvX.v, query[p])
        cost_T = MST(list(T_vX))
        # print(cost_T)
        if cost_T < best:
            print("ratio:",cost_T/best)
            best = cost_T
        UPDATE = False
        for d in D:
            if d.v == SvX.v and d.X == X_:
                update(P, Q, D, best, (SvX.v, P), SvX.cost + d.cost)
                UPDATE = True
        if UPDATE:
            continue
        if SvX.cost < best/2:
            for u in G[SvX.v]:
                update(P, Q, D, best, (u, SvX.X), SvX.cost + 1)
                for d in D:
                    if d.X.issubset(X_):
                        cost_ = d.cost
                        if SvX.cost + cost_ < 2/3*best:
                            update(P, Q, D, best, (SvX.v, d.X | SvX.X), SvX.cost + cost_)
    
    t3 = time.time()
    return t3 - t1, best



if __name__ == "__main__":
    datapath = "/data/LLMKG/CTKG/data/lmdb"
    graph = read_graph_from_file(datapath + "/train2id.txt")
    for g_num in [1]:
        queries = read_queries_from_fold(datapath, 200, g_num)
        i = 0
        with open(datapath+"/query/Pruned_exp_200_"+str(g_num)+".csv", "a") as f:
            for query in queries[:20]:
                S = {}
                i = i + 1
                print(i,query)
                for g in range(len(query)):
                    for s in query[g]:
                        S[s] = g
                t, cost = PrunedDP(graph, query, S)
                print(str(t)+","+str(cost))
                f.write(str(t)+","+str(cost)+"\n")
            f.close()
