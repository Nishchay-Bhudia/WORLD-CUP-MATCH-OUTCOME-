



import os
import math
import difflib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict

torch.manual_seed(42)
np.random.seed(42)


# group effect on ranking ... 

TOURNAMENT_TIERS = {
    'FIFA World Cup': 5,
    'Confederations Cup': 4,
    'Copa América': 4,
    'UEFA Euro': 4,
    'AFC Asian Cup': 4,
    'African Cup of Nations': 4,
    'Gold Cup': 3,
    'UEFA Nations League': 3,
    'CONCACAF Nations League': 3,
    'UEFA Euro qualification': 3,
    'FIFA World Cup qualification': 3,
    'Copa América qualification': 3,
    'African Cup of Nations qualification': 3,
    'AFC Asian Cup qualification': 3,
    'CONCACAF Nations League qualification': 3,
    'Gold Cup qualification': 3,
    'EAFF Championship': 2,
    'WAFF Championship': 2,
    'Gulf Cup': 2,
    'CFU Caribbean Cup': 2,
    'Oceania Nations Cup': 2,
    'COSAFA Cup': 2,
    'CAFA Nations Cup': 2,
    'ABCS Tournament': 2,
    'Superclásico de las Américas': 2,
    'CONMEBOL–UEFA Cup of Champions': 2,
}

def get_tier(tournament: str) -> int:
    return TOURNAMENT_TIERS.get(tournament, 1)

