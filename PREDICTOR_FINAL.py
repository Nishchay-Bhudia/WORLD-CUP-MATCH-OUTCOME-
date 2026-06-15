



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

def get_k_factor(tournament: str) -> int:
    tier = get_tier(tournament)
    return {5: 60, 4: 50, 3: 40, 2: 25, 1: 10}[tier]

CONFEDERATION_MAP = {
    **{t: 'UEFA' for t in [
        'Albania','Andorra','Armenia','Austria','Azerbaijan','Belarus','Belgium',
        'Bosnia and Herzegovina','Bulgaria','Croatia','Cyprus','Czech Republic',
        'Denmark','England','Estonia','Faroe Islands','Finland','France','Georgia',
        'Germany','Gibraltar','Greece','Hungary','Iceland','Ireland','Israel','Italy',
        'Kazakhstan','Kosovo','Latvia','Liechtenstein','Lithuania','Luxembourg',
        'Malta','Moldova','Montenegro','Netherlands','North Macedonia','Northern Ireland',
        'Norway','Poland','Portugal','Romania','Russia','San Marino','Scotland',
        'Serbia','Slovakia','Slovenia','Spain','Sweden','Switzerland','Turkey',
        'Ukraine','Wales',
    ]},
    **{t: 'CONMEBOL' for t in [
        'Argentina','Bolivia','Brazil','Chile','Colombia','Ecuador','Paraguay',
        'Peru','Uruguay','Venezuela',
    ]},
    **{t: 'CONCACAF' for t in [
        'Antigua and Barbuda','Aruba','Bahamas','Barbados','Belize','Bermuda',
        'Canada','Cayman Islands','Costa Rica','Cuba','Curaçao','Dominican Republic',
        'El Salvador','Grenada','Guatemala','Haiti','Honduras','Jamaica','Mexico',
        'Montserrat','Nicaragua','Panama','Puerto Rico','Saint Kitts and Nevis',
        'Saint Lucia','Saint Vincent and the Grenadines','Trinidad and Tobago',
        'Turks and Caicos Islands','United States','United States Virgin Islands',
    ]},
    **{t: 'CAF' for t in [
        'Algeria','Angola','Benin','Botswana','Burkina Faso','Burundi','Cameroon',
        'Cape Verde','Central African Republic','Chad','Comoros','Congo',
        'Democratic Republic of the Congo','Djibouti','Egypt','Equatorial Guinea',
        'Eritrea','Eswatini','Ethiopia','Gabon','Gambia','Ghana','Guinea',
        'Guinea-Bissau','Ivory Coast','Kenya','Lesotho','Liberia','Libya',
        'Madagascar','Malawi','Mali','Mauritania','Mauritius','Morocco','Mozambique',
        'Namibia','Niger','Nigeria','Rwanda','São Tomé and Príncipe','Senegal',
        'Sierra Leone','Somalia','South Africa','South Sudan','Sudan','Tanzania',
        'Togo','Tunisia','Uganda','Zambia','Zimbabwe',
    ]},
    **{t: 'AFC' for t in [
        'Afghanistan','Australia','Bahrain','Bangladesh','Bhutan','Cambodia','China',
        'Chinese Taipei','Guam','Hong Kong','India','Indonesia','Iran','Iraq','Japan',
        'Jordan','Kuwait','Kyrgyzstan','Laos','Lebanon','Macau','Malaysia','Maldives',
        'Mongolia','Myanmar','Nepal','North Korea','Oman','Pakistan','Palestine',
        'Philippines','Qatar','Saudi Arabia','Singapore','South Korea','Sri Lanka',
        'Syria','Tajikistan','Thailand','Timor-Leste','Turkmenistan','United Arab Emirates',
        'Uzbekistan','Vietnam','Yemen',
    ]},
    **{t: 'OFC' for t in [
        'American Samoa','Cook Islands','Fiji','New Caledonia','New Zealand',
        'Papua New Guinea','Samoa','Solomon Islands','Tahiti','Tonga','Vanuatu',
    ]},
}
CONFEDERATIONS = ['AFC', 'CAF', 'CONCACAF', 'CONMEBOL', 'OFC', 'UEFA', 'OTHER']
CONF_TO_IDX = {c: i for i, c in enumerate(CONFEDERATIONS)}

def get_confederation(team: str) -> str:
    return CONFEDERATION_MAP.get(team, 'OTHER')


# data prep stuff
