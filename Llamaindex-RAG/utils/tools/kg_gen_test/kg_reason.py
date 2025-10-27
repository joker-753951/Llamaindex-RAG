import numpy as np
import json
import time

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

def read_txt_to_array(file_path:str):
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
            row = list(map(int, line.strip().split('\t')))
            array.append(row)
    return array

def read_queries_from_fold(datapath:str, q_num:int, g_num:int):
    querypath = datapath + "/query/" + "query_" + str(q_num) + "_" + str(g_num) + "/"
    queryset = []
    for i in range(q_num):
        queryset.append(read_txt_to_array(querypath+str(q_num)+"_"+str(g_num)+"_"+str(i)+".txt"))
    return queryset