#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#install torch_geometric
get_ipython().system('pip install torch_geometric')


# In[ ]:


#import ML libraries
import pandas as pd
import numpy as np
import torch as torch
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm
import time

# Graph-building
import networkx as nx

#GNN
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

#data functions
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split


# In[ ]:


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# # Optimization Setup

# Some imports will be redundant, they are copied from the RL_code notebook

# In[ ]:


get_ipython().system('pip install -r requirements_windows.txt #import this txt file')


# In[ ]:


# General
import json
import random
import time
import random


# Data processing
import pandas as pd
import numpy as np

# Working with lat & long distances
from geopy.distance import geodesic
from sklearn.metrics import pairwise_distances
from math import radians
from math import radians, sin, cos, sqrt, atan2

# Triangulation
from scipy.spatial import Delaunay

# Graph-building
import networkx as nx
from collections import defaultdict

# Optimization
# from pymoo.core.problem import Problem
# from pymoo.optimize import minimize
# from pymoo.core.sampling import Sampling
# from pymoo.algorithms.moo.nsga2 import NSGA2
# from pymoo.operators.crossover.sbx import SBX
# from pymoo.operators.mutation.pm import PM
# from pymoo.algorithms.soo.nonconvex.ga import GA

# Visualization
import folium
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# # GNN Definition

# In[ ]:


#use Torch GCNCOnv
class GCN(torch.nn.Module):
  def __init__(self, input_dim, hidden_dim, num_gnn_layers, output_dim=1):
    super(GCN, self).__init__()

    #define layers GNN encoding layers
    self.gnn_layers = torch.nn.ModuleList()
    for i in range(num_gnn_layers):
      if i == 0:
        self.gnn_layers.append(GCNConv(input_dim, hidden_dim))
        prev_dim = hidden_dim
        next_dim = prev_dim * 2
      else:
        self.gnn_layers.append(GCNConv(prev_dim, next_dim))
        prev_dim = next_dim
        next_dim = prev_dim * 2

    #predict each edge in edge index
    self.edge_mlp_predictor = nn.Sequential(
      nn.Linear(2*prev_dim, prev_dim),
      nn.ReLU(),
      nn.Linear(prev_dim, 1)
    )

  #define forward pass
  def forward(self, x, edge_index):
    for layer in self.gnn_layers:
      x = layer(x, edge_index).relu()
    #predict edges
    src, dst = edge_index
    edge_features = torch.cat([x[src], x[dst]], dim=1)
    x = self.edge_mlp_predictor(edge_features)
    return x.view(-1)


# # Model Functions

# In[ ]:


#define training function
def train(model, train_loader, optimizer, criterion, epoch):
  model.train()
  total_loss = 0
  #use progress bar to track
  for data in tqdm.tqdm(train_loader):
    data = data.to(device)
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out, data.y.float())
    loss.backward()
    optimizer.step()
    total_loss += loss.item()
  print(f"Epoch: {epoch}, Loss: {total_loss/len(train_loader)}")
  return total_loss/len(train_loader)


# In[ ]:


#define testing function
def test(model, test_loader, criterion):
  model.eval()
  test_loss = 0
  with torch.no_grad():
    for data in tqdm.tqdm(test_loader):
      data = data.to(device)
      out = model(data.x, data.edge_index)
      test_loss += criterion(out, data.y).item()
  return test_loss


# In[ ]:


#define a function to get the actual model prediction
def get_prediction(model, data):
  model.eval()
  #ensure everything on same device
  data = data.to(device)
  with torch.no_grad():
    out = model(data.x, data.edge_index)
  adjacency_pred = torch.zeros(data.x.shape[0], data.x.shape[0]).to(device)
  adjacency_pred[data.edge_index[0], data.edge_index[1]] = torch.sigmoid(out)
  adjacency_pred[data.edge_index[1], data.edge_index[0]] = torch.sigmoid(out)
  return adjacency_pred


# # Data Generation

# In[ ]:


#generate list of random graphs represented by adjacency matrix (10 nodes)
graph_list = []
for i in range(10000):
  #generate undirected graph
  rand_graph = np.random.randint(0, 2, size=(50, 50))
  #make graph symmetric
  rand_graph = rand_graph + rand_graph.T
  #set all values to 1 or 0
  rand_graph = np.where(rand_graph > 0, 1, 0)
  #append
  graph_list.append(rand_graph)
  #print graph
  if i <10:
    print(f"Graph {i+1}:")
    print(rand_graph)
    print()


# In[ ]:


#for sake of testing, use MST as ground truth
mst_list = []

#Use a MST solver to generate MSTs represented by adjancency graphs
for i, graph in enumerate(graph_list):
  #create graph
  G = nx.from_numpy_array(graph)
  #find MST
  mst = nx.minimum_spanning_tree(G)
  #convert to numpy array
  mst_np = nx.to_numpy_array(mst)
  #append
  mst_list.append(mst_np)

  #print
  if i < 10:
    print(f"MST {i+1}:")
    print(mst_np)
    print()


# In[ ]:


#print the number of positive edges in first mst and sum of edges
#print all indices where mst is positive
print(f"Sum of edges in first mst: {np.sum(mst_list[0])}")
print(f"Number of positive edges in first mst: {np.count_nonzero(mst_list[0])}")


# In[ ]:


#mst list is y values, graph list is x values, turn into train and test loaders
x_train, x_test, y_train, y_test = train_test_split(graph_list, mst_list, test_size=0.2, random_state=42)

#make train_data and test_data
train_data = []
test_data = []

#convert to torch tensors
for i in range(len(x_train)):
  #build edge index
  edge_index = torch.tensor(np.where(x_train[i] > 0), dtype=torch.long)
  #build y labels
  y_edges = y_train[i][edge_index[0], edge_index[1]]
  y_labels = torch.tensor(y_edges, dtype=torch.float)
  train_data.append(Data(x=torch.tensor(x_train[i], dtype=torch.float), edge_index=edge_index))
  train_data[i].y = y_labels
for i in range(len(x_test)):
  #build edge index
  edge_index = torch.tensor(np.where(x_test[i] > 0), dtype=torch.long)
  #build y labels
  y_edges = y_test[i][edge_index[0], edge_index[1]]
  y_labels = torch.tensor(y_edges, dtype=torch.float)
  test_data.append(Data(x=torch.tensor(x_test[i], dtype=torch.float), edge_index=edge_index))
  test_data[i].y = y_labels
#ensure everything on write device
train_data = [data.to(device) for data in train_data]
test_data = [data.to(device) for data in test_data]

#print shape of data
print(f"Train data shape: {len(train_data)}")
print(f"Test data shape: {len(test_data)}")
print(f"Train data shape: {train_data[0]}")
print(f"Test data shape: {test_data[0]}")


# # Training on Simulated Data

# In[ ]:


model = GCN(input_dim=-1, hidden_dim=32, num_gnn_layers=3, output_dim=1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

#the model biases to predict 0s for everything, weight the loss to compensate
#define the positive weight to be proportional to how sparse the graph is
num_min_edges = train_data[0].y.shape[0]
#num_max_edges = num_min_edges**2
pos_weight = num_min_edges/2
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight)) #this must be tuned for actual application
epochs = 5

#setup training and test loader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
#make sure on right device
model = model.to(device)


#track time
start_time = time.time()
last_time = start_time
#train model
for epoch in range(epochs):
  train_loss = train(model, train_loader, optimizer, criterion, epoch)
  #track total time and epoch time
  curr_time = time.time()
  epoch_time = curr_time - last_time
  last_time = curr_time
  total_time = curr_time - start_time

  #print loss and time
  print(f"Epoch: {epoch}, Loss: {train_loss}, Epoch Time: {epoch_time}, Total Time: {total_time}")


# In[ ]:


#Test results
test_loss = test(model, test_loader, criterion)
print(f"Test Loss: {test_loss}")


# In[ ]:


#get prediction on first train item
pred = get_prediction(model, train_data[0])
print(f"Prediction: {pred}")
#reconstruct adjacency mst from edge array
actual_adj = torch.zeros(train_data[0].x.shape[0], train_data[0].x.shape[0]).to(device)
actual_adj[train_data[0].edge_index[0], train_data[0].edge_index[1]] = train_data[0].y
print(f"Actual: {actual_adj}")


# In[ ]:


#repeat on test
pred = get_prediction(model, test_data[0])
print(f"Prediction: {pred}")
#reconstruct adjacency matrix
actual_adj = torch.zeros(test_data[0].x.shape[0], test_data[0].x.shape[0]).to(device)
actual_adj[test_data[0].edge_index[0], test_data[0].edge_index[1]] = test_data[0].y
print(f"Actual: {actual_adj}")


# # Load Data

# In[ ]:


#define function to parse saved graph into list of nx graphs
from data import *
#run the main function from data
demand_mtx, traffic_zone_index = parse_tts_flows('raw_data/tts_TZ_OD.txt')
all_zones = sorted(list(traffic_zone_index.keys()))
zones_train, zones_val, zones_test = create_test_val_train_sets(all_zones)
print(len(zones_train), len(zones_val), len(zones_test))
start = time.process_time()
for graph in get_gnn_graphs(zones_train, demand_mtx, traffic_zone_index):
  print(hub_zones)
print('Total graph generating time (min):', (time.process_time() - start)/60)


# In[ ]:


#define function to convert list of NX graphs to data for model
def nx_graph_to_data(graph_list):
  #convert to torch tensors
  data_list = []
  for i in range(len(graph_list)):
    #build edge index
    edge_index = torch.tensor(np.where(graph_list[i] > 0), dtype=torch.long)
    #convert graph to torch
    data_list.append(Data(x=torch.tensor(graph_list[i], dtype=torch.float), edge_index=edge_index))
  data_tensor = [data.to(device) for data in data_list]
  return data_tensor


# In[ ]:


#set aside test data for later
non_test_data, test_data = train_test_split(graph_list, test_size=0.2, random_state=42)
#split data into train and validation
train_data, val_data = train_test_split(non_test_data, test_size=0.2, random_state=42)

#convert to tensor
train_data = nx_graph_to_data(train_data)
val_data = nx_graph_to_data(val_data)


# # Adapt GNN for policy gradient

# In[1]:


#define new training step
def rl_train_step(model, optimizer, data):
  #setup model for train
  model.train()
  data.to(device)

  #get model logits
  logits = model(data.x, data.edge_index)
  #get distribution over edges
  distribution = torch.distributions.Bernoulli(logits=logits)

  #get action
  action = distribution.sample()
  #compute log probability
  log_prob = distribution.log_prob(action).sum()

  #get reward
  reward = cost_function(data, action)
  reward = torch.tensor(reward, dtype=torch.float, device=device)

  #compute loss
  loss = -log_prob * reward

  #backprop
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()

  return loss.item(), reward.item()


# In[ ]:


#define single train epoch
def train_epoch(model, optimizer, data_loader):
  total_loss = 0
  total_reward = 0
  for data in tqdm.tqdm(data_loader):
    loss, reward = rl_train_step(model, optimizer, data)
    total_loss += loss
    total_reward += reward
  return total_loss, total_reward


# # Train on Actual Data

# In[ ]:


#define full training loop
def train_model(model, optimizer, criterion, train_loader, val_loader, epochs):
  for epoch in range(epochs):
    train_epoch(model, optimizer, train_loader, epoch)
    val_loss = test(model, val_loader, criterion)
    #give update
    print(f"Epoch: {epoch}, Train Loss: {train_loss}, Val Loss: {val_loss}")


# In[ ]:


#initialize model
model = GCN(input_dim=-1, hidden_dim=32, num_gnn_layers=3, output_dim=1).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

criterion = torch.nn.BCEWithLogitsLoss()
epochs = 5

#setup data loaders
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
val_loader = DataLoader(val_data, batch_size=64, shuffle=False)

#pos_weight = num_min_edges/2
#criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight)) #this must be tuned for actual application


# In[ ]:


#run training loop with model
train_model(model, optimizer, criterion, train_loader, val_loader, epochs)


# # Deprecated
