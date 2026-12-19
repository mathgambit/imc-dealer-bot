import math
import time
import numpy as np
KAPPA = 7.5e-07
PUSH_LEN = 200
PHI = 0.5 ** 0.1
CUSTOMER_TYPES = {'AU3P': 1, 'WX2F': 1, 'ZE1K': 1, 'CJ4N': -1, 'DQ2W': -1, 'RT3B': -1}
NEG = -1e+18
OWN_GAP_SD = {'P031': 0.163, 'P032': 0.317, 'P033': 0.104, 'P034': 0.326, 'P035': 0.107, 'P036': 0.104, 'P037': 0.361, 'P038': 0.102, 'P039': 1.04, 'P040': 0.175, 'P041': 0.052, 'P042': 0.265, 'P043': 0.424, 'P044': 0.321, 'P045': 0.677, 'P046': 0.122, 'P047': 0.173, 'P048': 0.117, 'P049': 0.736, 'P050': 1.106, 'P051': 0.444, 'P052': 0.499, 'P053': 0.232, 'P054': 0.06, 'P055': 0.054, 'P056': 0.372, 'P057': 0.843, 'P058': 1.551, 'P059': 1.477, 'P060': 0.372, 'P061': 1.399, 'P062': 0.194, 'P063': 1.419, 'P064': 0.076, 'P065': 0.065, 'P066': 0.093, 'P067': 0.259, 'P068': 0.569, 'P069': 3.319, 'P070': 0.087, 'P071': 0.347, 'P072': 1.431, 'P073': 0.834, 'P074': 1.405, 'P075': 0.213, 'P076': 1.098, 'P077': 0.097, 'P078': 0.4, 'P079': 3.169, 'P080': 4.214, 'P081': 0.057, 'P082': 0.293, 'P083': 0.064, 'P084': 0.392, 'P085': 0.318, 'P086': 0.629, 'P087': 0.17, 'P088': 0.665, 'P089': 0.05, 'P090': 4.349, 'P091': 0.303, 'P092': 1.141, 'P093': 0.145, 'P094': 1.196, 'P095': 0.687, 'P096': 1.34, 'P097': 0.105, 'P098': 0.65, 'P099': 0.112, 'P100': 1.545, 'P101': 0.963, 'P102': 0.325, 'P103': 0.074, 'P104': 0.112, 'P105': 0.12, 'P106': 0.38, 'P107': 0.214, 'P108': 1.675, 'P109': 0.463, 'P110': 0.472, 'P111': 0.272, 'P112': 0.224, 'P113': 0.247, 'P114': 0.122, 'P115': 0.634, 'P116': 0.428, 'P117': 0.45, 'P118': 4.272, 'P119': 2.424, 'P120': 0.988, 'P121': 0.165, 'P122': 0.804, 'P123': 0.833, 'P124': 1.25, 'P125': 0.339, 'P126': 0.05, 'P127': 0.201, 'P128': 0.077, 'P129': 1.03, 'P130': 0.102, 'P131': 0.25, 'P132': 7.763, 'P133': 0.292, 'P134': 0.375, 'P135': 0.301, 'P136': 0.05, 'P137': 0.817, 'P138': 0.176, 'P139': 0.199, 'P140': 5.329, 'P141': 0.274, 'P142': 0.319, 'P143': 0.241, 'P144': 1.008, 'P145': 0.187, 'P146': 0.107, 'P147': 5.076, 'P148': 0.267, 'P149': 0.799, 'P150': 1.667, 'P151': 4.796, 'P152': 0.545, 'P153': 0.712, 'P154': 0.527, 'P155': 0.162, 'P156': 0.119, 'P157': 2.213, 'P158': 0.777, 'P159': 0.338, 'P160': 4.789, 'P161': 0.294, 'P162': 0.877, 'P163': 2.788, 'P164': 0.082, 'P165': 0.088, 'P166': 0.302, 'P167': 0.05, 'P168': 0.87, 'P169': 0.927, 'P170': 1.754, 'P171': 5.592, 'P172': 0.396, 'P173': 2.932, 'P174': 0.571, 'P175': 0.145, 'P176': 4.548, 'P177': 0.052, 'P178': 0.095, 'P179': 0.052, 'P180': 0.124, 'P181': 0.188, 'P182': 9.944, 'P183': 0.153, 'P184': 0.282, 'P185': 3.326, 'P186': 0.148, 'P187': 0.167, 'P188': 0.488, 'P189': 3.079, 'P190': 0.606, 'P191': 6.844, 'P192': 0.222, 'P193': 8.776, 'P194': 0.413, 'P195': 0.085, 'P196': 0.05, 'P197': 0.325, 'P198': 2.272, 'P199': 0.46, 'P200': 0.416}
RULES = {'P031': ([('P025', 2.0), ('P017', 1.5), ('P026', 0.25)], 0.0), 'P032': ([('P029', 0.5), ('P013', 2.0), ('P031', 0.25), ('P012', 1.5), ('P002', 0.25)], 77.09), 'P033': ([('P002', 1.5)], 0.0), 'P034': ([('P031', 2.0)], 0.0), 'P035': ([('P014', 3.0)], 0.0), 'P036': ([('P001', 1.0), ('P024', -0.25)], 32.96), 'P037': ([('P013', 1.0), ('P009', 0.25), ('P036', 1.5), ('P028', 2.0), ('P025', 2.0)], 0.0), 'P038': ([('P022', 1.0), ('P017', -0.5)], 203.15), 'P039': ([('P006', 0.5), ('P025', 1.5), ('P011', 0.5), ('P037', 2.0), ('P015', 2.0)], 5.38), 'P040': ([('P009', 2.0), ('P005', 0.5), ('P010', 0.5)], 31.39), 'P041': ([('P033', 0.5)], 0.0), 'P042': ([('P021', 1.5), ('P029', 0.5), ('P041', 2.0)], 25.0), 'P043': ([('P018', 1.5), ('P006', 2.0), ('P019', 1.0), ('P037', 0.25)], 28.03), 'P044': ([('P016', 1.0), ('P037', -0.25)], 706.93), 'P045': ([('P042', 2.0), ('P024', 1.0), ('P017', 2.0)], 24.89), 'P046': ([('P030', 1.0), ('P024', -1.0)], 248.32), 'P047': ([('P031', 1.0), ('P030', -0.5)], 49.5), 'P048': ([('P041', 0.25), ('P002', 1.5)], 0.0), 'P049': ([('P042', 1.5), ('P045', 0.5)], 0.0), 'P050': ([('P031', 1.0), ('P034', -1.0)], 2538.77), 'P051': ([('P040', 0.25), ('P036', 0.25), ('P048', 0.25), ('P003', 1.5), ('P050', 0.25)], 0.0), 'P052': ([('P017', 1.0), ('P035', 1.5), ('P008', 1.0), ('P039', 0.25)], 0.0), 'P053': ([('P010', 1.0), ('P036', 1.5)], 0.0), 'P054': ([('P028', 1.5)], 0.0), 'P055': ([('P035', 0.5)], 0.0), 'P056': ([('P046', 3.0)], 10.0), 'P057': ([('P049', 1.0), ('P001', -1.0)], 404.57), 'P058': ([('P045', 2.0), ('P027', 0.5), ('P007', 1.0), ('P016', 1.5), ('P023', 0.5)], 34.11), 'P059': ([('P054', 0.25), ('P045', 2.0), ('P006', 2.0)], 0.0), 'P060': ([('P029', 0.5), ('P054', 1.5), ('P046', 2.0)], 0.0), 'P061': ([('P040', 1.0), ('P057', -0.5)], 3292.54), 'P062': ([('P012', 1.0), ('P020', -1.0)], 367.8), 'P063': ([('P035', 1.0), ('P051', -1.0)], 3510.42), 'P064': ([('P011', 0.25), ('P004', 0.5), ('P017', 0.5)], 0.5), 'P065': ([('P025', 2.0)], 0.0), 'P066': ([('P009', 1.0), ('P023', -0.25)], 117.17), 'P067': ([('P046', 1.0), ('P033', -0.5)], 377.28), 'P068': ([('P017', 0.5), ('P034', 1.5), ('P035', 0.5)], 0.0), 'P069': ([('P050', 3.0)], 0.0), 'P070': ([('P004', 1.5)], 0.0), 'P071': ([('P002', 1.0), ('P001', -1.0)], 745.71), 'P072': ([('P059', 1.0), ('P043', -0.25)], 120.76), 'P073': ([('P044', 2.0), ('P003', 2.0), ('P022', 0.25), ('P012', 1.5)], 14.9), 'P074': ([('P057', 1.5), ('P007', 2.0), ('P016', 1.0)], 0.0), 'P075': ([('P038', 1.0), ('P028', 2.0), ('P014', 0.5)], 25.67), 'P076': ([('P011', 0.25), ('P046', 2.0), ('P027', 1.5), ('P060', 2.0), ('P009', 0.5)], 10.0), 'P077': ([('P065', 1.5)], 0.0), 'P078': ([('P056', 0.25), ('P021', 1.5), ('P036', 1.5), ('P011', 0.25)], 38.0), 'P079': ([('P018', 2.0), ('P005', 1.5), ('P024', 2.0), ('P072', 2.0)], 10.0), 'P080': ([('P074', 3.0)], 0.0), 'P081': ([('P012', 0.5), ('P023', 0.25)], 21.85), 'P082': ([('P046', 1.0), ('P024', 1.5), ('P023', 0.5), ('P010', 0.5), ('P018', 0.5)], 10.12), 'P083': ([('P024', 2.0)], 0.0), 'P084': ([('P024', 0.25), ('P010', 1.0), ('P028', 1.0), ('P030', 0.25), ('P039', 0.25)], 0.0), 'P085': ([('P021', 1.0), ('P012', 2.0), ('P041', 2.0)], 49.24), 'P086': ([('P084', 1.0), ('P054', 2.0), ('P016', 2.0)], 3.93), 'P087': ([('P081', 3.0)], 0.0), 'P088': ([('P045', 1.0), ('P010', -0.25)], 15.25), 'P089': ([('P022', 0.5)], 0.0), 'P090': ([('P070', 1.5), ('P080', 1.0)], 8.49), 'P091': ([('P020', 2.0), ('P030', 0.5), ('P087', 1.0)], 47.24), 'P092': ([('P002', 0.5), ('P050', 1.0)], 0.0), 'P093': ([('P027', 1.0), ('P019', -0.5)], 290.26), 'P094': ([('P008', 0.5), ('P038', 1.0), ('P010', 0.5), ('P045', 1.5), ('P006', 0.5)], 0.0), 'P095': ([('P094', 0.5), ('P009', 0.25), ('P015', 0.25), ('P017', 1.0)], 0.0), 'P096': ([('P065', 0.25), ('P002', 0.5), ('P027', 1.5), ('P013', 2.0), ('P068', 2.0)], 0.0), 'P097': ([('P019', 1.0), ('P030', -0.5)], 90.16), 'P098': ([('P050', 0.5), ('P002', 0.25), ('P028', 2.0)], 0.0), 'P099': ([('P027', 3.0)], 0.0), 'P100': ([('P074', 1.0), ('P083', 2.0), ('P008', 0.5)], 0.0), 'P101': ([('P044', 3.0)], 0.0), 'P102': ([('P021', 1.0), ('P028', 0.5), ('P042', 0.5), ('P015', 1.0)], 0.0), 'P103': ([('P070', 0.25), ('P004', 0.25), ('P029', 0.5)], 0.0), 'P104': ([('P003', 0.5), ('P028', 2.0)], 20.05), 'P105': ([('P029', 1.0), ('P005', -0.5)], 127.18), 'P106': ([('P084', 1.0), ('P028', -0.5)], 16.31), 'P107': ([('P027', 1.0), ('P105', -0.5)], 473.71), 'P108': ([('P064', 2.0), ('P103', 0.5), ('P026', 0.5), ('P063', 1.0)], 45.3), 'P109': ([('P091', 0.25), ('P019', 1.0), ('P015', 2.0), ('P010', 1.5)], 0.0), 'P110': ([('P029', 2.0), ('P066', 2.0), ('P023', 2.0)], 0.0), 'P111': ([('P091', 0.25), ('P093', 0.5), ('P004', 1.5), ('P021', 0.5)], 0.0), 'P112': ([('P029', 1.0), ('P016', 1.5), ('P019', 0.5), ('P014', 0.5), ('P008', 0.25)], 0.0), 'P113': ([('P023', 1.5), ('P009', 0.5), ('P004', 1.5), ('P030', 0.5)], 35.82), 'P114': ([('P003', 1.0), ('P006', -0.5)], 206.79), 'P115': ([('P032', 2.0)], 0.0), 'P116': ([('P008', 0.5), ('P051', 0.25), ('P046', 1.0), ('P035', 1.5)], 41.0), 'P117': ([('P010', 1.5), ('P001', 1.0), ('P008', 2.0), ('P017', 1.5), ('P040', 0.5)], 43.0), 'P118': ([('P090', 1.0), ('P096', -0.25)], 517.49), 'P119': ([('P021', 2.0), ('P012', 1.0), ('P014', 0.25), ('P076', 2.0), ('P006', 0.25)], 2.98), 'P120': ([('P098', 1.5), ('P009', 0.25)], 0.0), 'P121': ([('P083', 1.0), ('P021', -0.5)], 276.69), 'P122': ([('P075', 2.0), ('P004', 0.25), ('P026', 0.5), ('P107', 1.5)], 0.0), 'P123': ([('P044', 2.0), ('P115', 0.25), ('P025', 1.0)], 0.0), 'P124': ([('P073', 1.5)], 0.0), 'P125': ([('P011', 0.5), ('P020', 1.0), ('P013', 2.0), ('P010', 2.0)], 0.0), 'P126': ([('P024', 0.25), ('P004', 0.25)], 0.0), 'P127': ([('P003', 2.0), ('P018', 1.0), ('P005', 0.5)], 0.0), 'P128': ([('P025', 1.0), ('P004', -0.25)], 118.64), 'P129': ([('P095', 1.5)], 0.0), 'P130': ([('P023', 1.5)], 0.0), 'P131': ([('P052', 0.5)], 0.0), 'P132': ([('P021', 1.0), ('P068', 1.5), ('P010', 2.0), ('P069', 2.0), ('P018', 0.5)], 0.5), 'P133': ([('P019', 1.0), ('P093', 1.5)], 0.0), 'P134': ([('P015', 1.0), ('P021', 2.0), ('P003', 1.5), ('P011', 0.5)], 35.5), 'P135': ([('P010', 0.25), ('P013', 2.0), ('P029', 0.25), ('P007', 2.0), ('P027', 2.0)], 20.88), 'P136': ([('P019', 0.25), ('P064', 0.25)], 0.0), 'P137': ([('P025', 1.0), ('P038', 0.5), ('P062', 0.5), ('P043', 1.5)], 0.0), 'P138': ([('P009', 1.0), ('P007', 0.25), ('P017', 2.0)], 24.45), 'P139': ([('P126', 0.5), ('P014', 2.0), ('P030', 2.0), ('P005', 1.5)], 0.0), 'P140': ([('P109', 1.0), ('P069', -0.5)], 13051.7), 'P141': ([('P018', 3.0)], 0.0), 'P142': ([('P102', 1.0), ('P028', -0.25)], 8.18), 'P143': ([('P105', 2.0)], 0.0), 'P144': ([('P078', 2.0), ('P139', 0.5), ('P053', 0.25), ('P017', 1.0)], 0.0), 'P145': ([('P017', 0.25), ('P081', 0.25), ('P023', 1.5), ('P053', 0.25)], 0.0), 'P146': ([('P014', 3.0)], 0.0), 'P147': ([('P132', 0.25), ('P105', 0.5), ('P074', 1.5), ('P017', 0.5), ('P086', 1.5)], 0.0), 'P148': ([('P028', 0.5), ('P099', 1.5), ('P010', 1.0)], 5.24), 'P149': ([('P120', 0.5), ('P008', 1.0), ('P018', 2.0), ('P020', 2.0)], 0.0), 'P150': ([('P039', 1.0), ('P082', -1.0)], 1841.05), 'P151': ([('P013', 1.0), ('P079', -0.5)], 12664.48), 'P152': ([('P111', 2.0)], 0.0), 'P153': ([('P063', 0.5)], 5.0), 'P154': ([('P018', 1.0), ('P110', 0.25), ('P026', 1.5), ('P145', 1.0)], 0.0), 'P155': ([('P001', 0.25), ('P006', 1.0), ('P012', 0.5), ('P005', 1.5)], 0.0), 'P156': ([('P002', 1.0), ('P008', 0.25), ('P021', 0.5)], 11.37), 'P157': ([('P001', 1.0), ('P153', -1.0)], 5660.02), 'P158': ([('P067', 3.0)], 0.0), 'P159': ([('P005', 1.0), ('P015', 0.25), ('P016', 1.0), ('P007', 1.5), ('P082', 0.5)], 21.26), 'P160': ([('P151', 1.0), ('P014', -0.5)], 22.4), 'P161': ([('P016', 1.0), ('P097', 1.5), ('P021', 1.0)], 10.72), 'P162': ([('P150', 0.5), ('P089', 1.5)], 48.29), 'P163': ([('P111', 1.0), ('P058', 1.5), ('P018', 1.0), ('P025', 1.5), ('P026', 0.5)], 12.17), 'P164': ([('P007', 2.0)], 0.0), 'P165': ([('P009', 1.0), ('P030', -0.5)], 103.56), 'P166': ([('P015', 2.0), ('P033', 1.0)], 0.0), 'P167': ([('P003', 0.25), ('P024', 1.0)], 5.0), 'P168': ([('P115', 1.0), ('P012', 1.5), ('P005', 0.25), ('P003', 0.25), ('P004', 2.0)], 24.75), 'P169': ([('P106', 1.0), ('P043', -0.5)], 1517.21), 'P170': ([('P160', 0.25), ('P142', 1.5), ('P027', 1.5)], 43.01), 'P171': ([('P009', 0.25), ('P025', 1.0), ('P127', 1.0), ('P023', 0.25), ('P140', 1.0)], 0.0), 'P172': ([('P009', 0.25), ('P112', 1.5), ('P024', 1.5)], 0.0), 'P173': ([('P119', 1.0), ('P131', 1.0), ('P112', 1.0), ('P023', 0.5)], 0.0), 'P174': ([('P006', 1.0), ('P014', 0.25), ('P013', 1.0), ('P016', 1.5), ('P113', 1.5)], 4.61), 'P175': ([('P077', 1.5)], 0.0), 'P176': ([('P118', 1.0), ('P006', 1.0), ('P051', 0.5)], 0.0), 'P177': ([('P018', 0.25), ('P004', 0.5)], 0.0), 'P178': ([('P020', 1.0), ('P002', -0.25)], 130.42), 'P179': ([('P036', 0.5)], 0.0), 'P180': ([('P003', 1.0), ('P146', -0.25)], 210.25), 'P181': ([('P013', 1.5), ('P012', 2.0)], 0.0), 'P182': ([('P006', 1.5), ('P076', 1.0), ('P003', 1.5), ('P090', 2.0)], 0.0), 'P183': ([('P023', 1.0), ('P180', -0.25)], 232.93), 'P184': ([('P008', 1.0), ('P011', -1.0)], 681.55), 'P185': ([('P016', 0.25), ('P072', 0.25), ('P030', 1.0), ('P074', 2.0), ('P023', 1.5)], 25.95), 'P186': ([('P021', 2.0)], 0.0), 'P187': ([('P009', 0.5), ('P005', 0.5), ('P002', 0.25), ('P027', 2.0), ('P046', 0.25)], 0.0), 'P188': ([('P001', 1.0), ('P125', 1.0), ('P011', 0.25), ('P025', 1.0)], 0.0), 'P189': ([('P005', 0.5), ('P003', 0.5), ('P098', 2.0), ('P021', 1.0), ('P185', 0.5)], 0.0), 'P190': ([('P068', 1.0), ('P027', 1.0)], 0.0), 'P191': ([('P026', 0.25), ('P176', 1.5)], 0.0), 'P192': ([('P021', 3.0)], 0.0), 'P193': ([('P018', 1.5), ('P097', 0.5), ('P184', 1.5), ('P118', 1.5), ('P162', 2.0)], 0.0), 'P194': ([('P006', 1.0), ('P030', 2.0), ('P026', 1.0), ('P015', 1.0), ('P029', 1.5)], 0.0), 'P195': ([('P003', 1.0), ('P030', -0.5)], 109.11), 'P196': ([('P016', 0.5)], 0.0), 'P197': ([('P098', 0.5)], 0.0), 'P198': ([('P001', 0.5), ('P004', 0.5), ('P076', 2.0)], 0.0), 'P199': ([('P009', 1.0), ('P017', 0.25), ('P005', 1.5), ('P006', 1.5), ('P047', 1.5)], 0.0), 'P200': ([('P177', 0.5), ('P011', 2.0), ('P084', 0.25), ('P001', 0.5), ('P021', 1.0)], 0.0)}
PRIOR = ((-0.025, -0.142, 0, 2), (0.017, -0.081, 0, 4), (-0.017, -0.049, 0, 10), (0.014, -0.155, 0, 2), (0.017, -0.061, 0, 10), (0.023, -0.068, 0, 10), (-0.06, -0.04, 0, 4), (0.018, -0.149, 0, 2), (-0.028, -0.037, 0, 10), (0.023, -0.081, 0, 4), (0.036, -0.109, 0, 4), (0.014, -0.062, 0, 10), (0.265, -0.36, 0, 2), (-0.177, -0.067, 0, 10), (-0.008, -0.078, 0, 4), (0.051, -0.128, 0, 2), (-0.232, -0.002, 1, 4), (0.03, -0.094, 0, 4), (-0.03, -0.156, 0, 2), (0.039, -0.094, 0, 10), (-0.06, -0.127, 0, 2), (-0.152, 0.007, 0, 4), (0.164, -0.261, 0, 2), (-0.326, -0.007, 0, 10), (0.157, -0.212, 0, 4), (0.055, -0.092, 0, 10), (0.066, -0.075, 0, 10), (-0.151, -0.11, 0, 2), (0.255, -0.272, 0, 10), (0.116, -0.141, 0, 2), (-0.872, 0.003, 0, 2), (-0.457, 0.001, 1, 2), (-0.802, 0.001, 1, 10), (-0.519, -0.004, 0, 4), (0.242, -0.194, 0, 10), (-0.248, -0.097, 0, 2), (-0.021, -0.027, 0, 10), (-0.04, -0.157, 0, 2), (-0.097, -0.017, 0, 4), (-0.113, -0.01, 0, 10), (-0.316, -0.011, 0, 4), (-0.162, -0.057, 0, 10), (-0.117, -0.006, 0, 4), (-0.065, -0.069, 0, 4), (-0.09, -0.036, 0, 10), (-0.377, -0.313, 0, 4), (-0.4, -0.168, 0, 10), (-0.787, -0.009, 1, 10), (-0.115, -0.015, 0, 10), (-0.142, -0.012, 0, 10))

def _transform(W, f, lo, hi, xs, flip=False):
    a = np.where(xs >= lo, W + f * xs, NEG)
    left = np.maximum.accumulate(a, axis=1) - f * xs
    b = np.where(xs <= hi, W - f * xs, NEG)
    right = np.maximum.accumulate(b[:, ::-1], axis=1)[:, ::-1] + f * xs
    V = np.maximum(np.maximum(left, right), W)
    if flip:
        fr = np.maximum.accumulate(np.where(xs < lo, W + f * xs, NEG)[:, ::-1], axis=1) - f * xs
        fl = np.maximum.accumulate(np.where(xs > hi, W - f * xs, NEG), axis=1)[:, ::-1] + f * xs
        V = np.maximum(V, np.maximum(fr, fl))
    return V

def _band(W, f, xs):
    a = np.argmax(W - f * xs, axis=-1)[..., None]
    b = (W.shape[-1] - 1 - np.argmax((W + f * xs)[..., ::-1], axis=-1))[..., None]
    Wa = np.take_along_axis(W, a, -1)
    Wb = np.take_along_axis(W, b, -1)
    i = np.arange(W.shape[-1])
    return np.where(i < a, Wa - f * (xs[a] - xs), np.where(i > b, Wb - f * (xs - xs[b]), W))

def _band_lim(W, f, xs, L, flip=False):
    M = (W.shape[-1] - 1) // 2
    o = M - L
    if o <= 0:
        return _band(W, f, xs)
    lo_, hi_ = (o, o + 2 * L + 1)
    inner, xi = (W[..., lo_:hi_], xs[lo_:hi_])
    V_in = _band(inner, f, xi)
    xr, xl = (xs[hi_:], xs[:lo_])
    best_sell = (inner + f * xi).max(axis=-1, keepdims=True)
    V_r = np.maximum(best_sell, np.maximum.accumulate(W[..., hi_:] + f * xr, axis=-1)) - f * xr
    best_buy = (inner - f * xi).max(axis=-1, keepdims=True)
    left = W[..., :lo_] - f * xl
    V_l = np.maximum(best_buy, np.maximum.accumulate(left[..., ::-1], axis=-1)[..., ::-1]) + f * xl
    if flip:
        V_r = np.maximum(V_r, np.maximum.accumulate((W[..., :lo_] + f * xl)[..., ::-1], axis=-1) - f * xr)
        V_l = np.maximum(V_l, np.maximum.accumulate(W[..., hi_:] - f * xr, axis=-1)[..., ::-1] + f * xl)
    return np.concatenate([V_l, V_in, V_r], axis=-1)

def _tauchen(nz, zmax, phi):
    z = np.linspace(-zmax, zmax, nz)
    h, s = (z[1] - z[0], math.sqrt(1 - phi * phi))
    cdf = np.vectorize(lambda u: 0.5 * (1.0 + math.erf(u / math.sqrt(2.0))))
    up = cdf((z[None, :] + h / 2 - phi * z[:, None]) / s)
    lo = cdf((z[None, :] - h / 2 - phi * z[:, None]) / s)
    T = up - lo
    T[:, 0] = up[:, 0]
    T[:, -1] = 1.0 - lo[:, -1]
    return (z, T)

class GapSDP:

    def __init__(self, Li, Le, fee, pen, sigma, phi, nz=31, zmax=4.0, dtype=np.float32, over=10, flip=False):
        self.Li, self.Le, self.fee, self.pen, self.sig, self.phi = (Li, Le, fee, pen, sigma, phi)
        self.flip = bool(flip)
        self.dt = dtype
        self.z, self.TM = _tauchen(nz, zmax, phi)
        self.z, self.TM = (self.z.astype(dtype), self.TM.astype(dtype))
        self.groups = []
        root = sigma <= 0
        for L in sorted(set(Li.tolist())):
            for is_root in (True, False):
                rows = np.where((Li == L) & (root == is_root))[0]
                if len(rows):
                    M = int(L) + int(over)
                    self.groups.append((rows, int(L), np.arange(-M, M + 1).astype(dtype), is_root))

    def _zg(self, rows, is_root):
        z = np.zeros(1, self.dt) if is_root else self.z
        return (z, (z[:, None, None] * self.sig[rows][None, :, None]).astype(self.dt))

    def solve(self, MU, checks, keep):
        it = self.solve_iter(MU, checks, keep)
        while True:
            try:
                next(it)
            except StopIteration as done:
                return done.value

    def solve_iter(self, MU, checks, keep, Lterm=None):
        H = MU.shape[1]
        out = {h: [] for h in keep}
        for rows, L, xs, is_root in self.groups:
            z, g = self._zg(rows, is_root)
            nz, n, nx = (len(z), len(rows), len(xs))
            f = self.fee[rows][None, :, None].astype(self.dt)
            c = self.pen[rows][None, :, None].astype(self.dt)
            X = xs[None, None, :]
            Lt = (self.Le if Lterm is None else Lterm)[rows][None, :, None]
            U = -X * g - (np.maximum(np.abs(X) - Lt, 0.0) * c).astype(self.dt)
            if H in out:
                out[H].append(U)
            exc = (np.maximum(np.abs(X) - L, 0.0) * c).astype(self.dt)
            mu = MU[rows].T.astype(self.dt)
            rev = ((self.phi - 1) * g).astype(self.dt)
            for h in range(H - 1, -1, -1):
                V = _band_lim(U, f, xs, L, self.flip)
                EV = V if is_root else (self.TM @ V.reshape(nz, n * nx)).reshape(nz, n, nx)
                U = X * (mu[h][None, :, None] + rev) + EV
                if checks[h]:
                    U = U - exc
                if h in out:
                    out[h].append(U)
                yield
        return out

    def _interp(self, U, rows, is_root, gnow):
        if is_root:
            return U[0]
        zz = np.clip(gnow[rows] / self.sig[rows], self.z[0], self.z[-1])
        k = np.clip(np.searchsorted(self.z, zz) - 1, 0, len(self.z) - 2)
        w = ((zz - self.z[k]) / (self.z[1] - self.z[0]))[:, None]
        ar = np.arange(len(rows))
        return U[k, ar, :] * (1 - w) + U[k + 1, ar, :] * w

    def act(self, Ug, x_prev, gnow):
        x = np.round(x_prev).astype(float)
        for (rows, L, xs, is_root), U in zip(self.groups, Ug):
            u = self._interp(U, rows, is_root, gnow)
            x0 = np.clip(x[rows], xs[0], xs[-1])
            lo = np.where(x0 < -L, x0, -L)
            hi = np.where(x0 > L, x0, L)
            if self.flip:
                hi = np.maximum(np.abs(x0), L)
                lo = -hi
            ok = (xs[None, :] >= lo[:, None]) & (xs[None, :] <= hi[:, None])
            dist = np.abs(xs[None, :] - x0[:, None])
            x[rows] = xs[np.argmax(np.where(ok, u - self.fee[rows][:, None] * dist - 1e-06 * dist, -1e+18), axis=1)]
        return x

    def fill_tables(self, Ucheck1, gnow, steps, mu_check, ext=0):
        out = []
        Tn = np.linalg.matrix_power(self.TM.astype(float), max(int(steps), 0))
        for (rows, L, xs, is_root), U in zip(self.groups, Ucheck1):
            f = self.fee[rows]
            V = _band_lim(U, f[None, :, None].astype(self.dt), xs, L, self.flip)
            if is_root:
                EV = V[0].astype(float)
                eg = np.zeros(len(rows))
            else:
                zz = np.clip(gnow[rows] / self.sig[rows], self.z[0], self.z[-1])
                k = np.clip(np.searchsorted(self.z, zz) - 1, 0, len(self.z) - 2)
                w = (zz - self.z[k]) / (self.z[1] - self.z[0])
                p = Tn[k] * (1 - w)[:, None] + Tn[k + 1] * w[:, None]
                EV = np.einsum('pz,zpx->px', p, V.astype(float))
                eg = self.phi ** max(int(steps) - 1, 0) * gnow[rows]
            M = (len(xs) - 1) // 2
            xe = np.arange(-(L + ext), L + ext + 1, dtype=float)
            inside = np.clip(xe, -M, M)
            EVe = EV[:, (inside + M).astype(int)] - f[:, None] * np.abs(xe - inside)[None, :]
            out.append(EVe + xe[None, :] * (mu_check[rows] + (self.phi - 1) * eg)[:, None])
        return out

def _sdp_setup(self):
    P = len(self.prods)
    Wg = np.zeros((P, P))
    for p in self.prods:
        i = self.idx[p]
        if p in RULES:
            Wg[i, i] = 1.0
            for q, c in RULES[p][0]:
                if q in RULES:
                    Wg[i] += c * Wg[self.idx[q]]
    sd = np.array([OWN_GAP_SD.get(p, 0.0) for p in self.prods])
    self._sig0 = np.sqrt(Wg ** 2 @ sd ** 2) if self.use_gap else np.zeros(P)
    self.sdp = self._new_sdp()
    self._cal = [0.0, 0.0, 0.0, 0, None]
    self._Aown = np.eye(P)
    self._Kown = np.zeros(P)
    for p in self.prods:
        if p in RULES:
            i = self.idx[p]
            for q, c in RULES[p][0]:
                self._Aown[i, self.idx[q]] -= c
            self._Kown[i] = RULES[p][1]
    self._sd_own = sd
    self.sgroups = []
    self.sgrp_of, self.srow_in = (np.zeros(P, dtype=int), np.zeros(P, dtype=int))
    for g, (rows, L, xs, is_root) in enumerate(self.sdp.groups):
        M = L + self.ext
        self.sgroups.append({'rows': rows, 'M': M, 'xs': np.arange(-M, M + 1, dtype=float)})
        self.sgrp_of[rows], self.srow_in[rows] = (g, np.arange(len(rows)))
    self._sdp_state, self._sdp_job, self._sdp_cache = (None, None, None)

def _new_sdp(self):
    return GapSDP(self.Li, self.Le, self.fee, self.pen * self.pen_mult, self._sig0 * self.gap_scale, self.phi, nz=self.sdp_nz, over=self.sdp_over, flip=self.flip)

def _calib_update(self, px, v):
    m = self._sd_own > 0
    z = (self._Aown @ px - self._Kown)[m] / self._sd_own[m]
    c = self._cal
    if self.cal_guard:
        if len(c) < 6:
            c += [np.zeros(len(z)), 0]
        c[5] += z
        c[6] += 1
        z = np.where((c[6] >= 20) & (np.abs(c[5] / c[6]) > self.cal_excl), 0.0, np.clip(z, -5.0, 5.0))
    if c[4] is not None and v == c[4][0] + 1:
        zp = c[4][1]
        if self.cal_guard:
            w = (zp != 0) & (z != 0)
            a, b = (zp[w], z[w])
            c[0] += float(a @ b)
            c[1] += float(a @ a)
            c[2] += float(b @ b)
            c[3] += int(w.sum())
        else:
            c[0] += float(zp @ z)
            c[1] += float(zp @ zp)
            c[2] += float(z @ z)
            c[3] += len(z)
    c[4] = (v, z)

def _cal_bad(self):
    bad = np.zeros(len(self.prods), dtype=bool)
    c = getattr(self, '_cal', None)
    if self.cal_guard and c is not None and (len(c) > 6) and (c[6] >= 20):
        bad[self._sd_own > 0] = np.abs(c[5] / c[6]) > self.cal_excl
    return bad

def _gap_clean(self, px, g):
    bad = self._cal_bad()
    if not bad.any():
        return g
    if getattr(self, '_Mown', None) is None:
        C = np.eye(len(self.prods)) - self._Aown
        C[:, ~self.is_derived] = 0.0
        self._Mown = np.linalg.inv(np.eye(len(self.prods)) - C)
    own = self._Aown @ px - self._Kown
    own[~self.is_derived | bad] = 0.0
    return self._Mown @ own

def _calib_adopt(self):
    sxy, sxx, syy, n = self._cal[:4]
    if not self.calibrate or n < self.cal_min or sxx <= 0:
        return False
    phi = min(0.995, max(0.3, sxy / sxx))
    s2 = max(1e-12, (syy - 2 * phi * sxy + phi * phi * sxx) / n)
    se_phi = math.sqrt(s2 / sxx)
    ch_phi = abs(phi - self.phi) > 3 * se_phi
    phi_use = phi if ch_phi else self.phi
    scale = math.sqrt(s2 / (1 - phi_use * phi_use))
    ch_scale = abs(scale - self.gap_scale) > max(3 * scale * math.sqrt(0.5 / n), 0.05 * self.gap_scale)
    if not (ch_phi or ch_scale):
        return False
    self.phi = phi_use
    if ch_scale:
        self.gap_scale = scale
    self.sdp = self._new_sdp()
    return True

def _sdp_plan(self, market, portfolio):
    key = (self.v, bool(market.get('closing'))) + (self._pos_key(portfolio) if self.fill_replan else ())
    if self._sdp_job is None and self._sdp_cache is not None and (self._sdp_cache[0] == key):
        self._layout = 'sdp'
        return (self._sdp_cache[1], self._sdp_cache[2])
    t0 = time.perf_counter()
    v = self.v
    T, fake = self._T_eff(market.get('interval_id') or 1)
    prices = market['prices']
    px = np.array([float(prices[p]) for p in self.prods])
    g = np.where(self.is_derived, px - (self.E @ px[self.ridx] + self.K), 0.0) if self.use_gap else np.zeros(len(px))
    g = self._gap_clean(px, g)
    if self.calibrate and self.use_gap:
        self._calib_update(px, v)
    pos = portfolio.get('positions', {})
    x0 = np.round(np.array([float(pos.get(p, 0.0)) for p in self.prods]))
    iid = market.get('interval_id') or 1
    closing = bool(market.get('closing'))
    check = self.ticks * iid if not closing else None
    want = (iid, closing, T)
    st, job = (self._sdp_state, self._sdp_job)
    if v < T and (job is None or (job['key'] != want and (not self.keep_job))) and (st is None or st['key'] != want):
        self._calib_adopt()
        H = T - v
        MU, _ = self._drift(prices, H, gap=False)
        checks = self._checks()
        hi = check + 1 + self.ticks - v if check is not None else H
        hi += 3 * self.ticks if self.keep_job else 0
        keep = set(range(0, min(hi, H) + 1)) | {H}
        job = self._sdp_job = {'key': want, 'v0': v, 'MU': MU, 'sdp': self.sdp, 'phi': self.phi, 'gen': self.sdp.solve_iter(MU, [v + h in checks for h in range(H)], keep, Lterm=self.Li if fake else None)}
    if job is not None:
        try:
            n = 0
            while n < self.sdp_steps if self.sdp_steps else time.perf_counter() - t0 < self.sdp_budget:
                next(job['gen'])
                n += 1
        except StopIteration as done:
            st = self._sdp_state = {'key': job['key'], 'v0': job['v0'], 'tabs': done.value, 'MU': job['MU'], 'sdp': job['sdp'], 'phi': job['phi']}
            job = self._sdp_job = None
    h = v - st['v0'] if st is not None else -1
    if st is None or h not in st['tabs'] or (job is not None and self.sdp_stale == 'ce'):
        return None
    targets = st['sdp'].act(st['tabs'][h], x0, g).astype(int)
    mu = st['MU'][:, h] if h < st['MU'].shape[1] else np.zeros(len(px))
    self._mu_next = mu + (st['phi'] - 1) * g
    Gtab = None
    if check is not None and st is not None and (check >= v) and (check + 1 - st['v0'] in st['tabs']):
        Gtab = st['sdp'].fill_tables(st['tabs'][check + 1 - st['v0']], g, check + 1 - v, st['MU'][:, check - st['v0']], ext=self.ext)
    self._sdp_g = g
    self._sdp_cache = (key, targets, Gtab)
    self._layout = 'sdp'
    return (targets, Gtab)

class Dealer:

    def __init__(self, n_intervals=100, ticks=10, closing_ticks=1, ext=40, lam_notional=0.0012, mu_order=0.05, small_order_bonus=0.05, budget_frac=0.12, budget_floor=40.0, lead_ratio=1.2, scale0=1.0, scale_min=0.05, scale_max=3.0, scale_up=1.15, scale_down=0.6, prior_weight=0.3, kernel_h=0.03, kernel_slope=0.25, size_mix=0.35, n_cand=90, cand_below=45, fill_iters=2, min_edge=-1000000000.0, max_edge=0.25, plan_time_budget=0.25, use_gap=True, use_push=True, pen_mult=1.0, planner='sdp', sdp_nz=15, sdp_over=10, sdp_budget=0.2, sdp_steps=0, sdp_stale='ce', calibrate=True, cal_min=500, give_up=0.0, give_up_orders=0.0, kernel_lr=0.0, type_mix=1.0, pace='best', cushion_hi=0.15, cushion_lo=0.05, plan_intervals=10, fill_replan=True, cal_guard=True, cal_excl=2.5, keep_job=False, uncap=True, uncap_n=40, uncap_max=20.0, leg_route=True, route_ord_bonus=1.5, route_ord_q=2, route_ord_px=1000.0, route_not_lam=0.0002, route_not_px=5000.0, route_rest=0.0, lead=True, lead_hi=1.15, lead_up=1.3, lead_down=0.7, lead_smin=0.1, lead_smax=4.0, lead_cost=0.025, lead_warm=5, elig_book=1.0, lead_rank=False, be_fallback=False, orders_trim=False, trim_from=0.65, trim_cushion=1.3, stale_guard=False, stale_sd=0.25, early_cut=False, flip=True, revflip=False, debug=False):
        self.use_gap, self.use_push, self.pen_mult = (use_gap, use_push, float(pen_mult))
        self.flip = bool(flip)
        self.revflip, self._rev = (bool(revflip), None)
        self.planner, self.sdp_nz, self.sdp_over = (planner, int(sdp_nz), int(sdp_over))
        self.sdp_budget = float(sdp_budget)
        self.sdp_steps = int(sdp_steps)
        self.sdp_stale = sdp_stale
        self.calibrate, self.cal_min, self.phi, self.gap_scale = (bool(calibrate), int(cal_min), PHI, 1.0)
        self.cal_guard, self.cal_excl = (bool(cal_guard), float(cal_excl))
        self.keep_job = bool(keep_job)
        self.plan_time_budget = plan_time_budget
        self.n_intervals, self.ticks, self.closing_ticks = (n_intervals, ticks, closing_ticks)
        self.lam, self.mu_order, self.small_bonus = (lam_notional, mu_order, small_order_bonus)
        self.budget_frac, self.budget_floor, self.lead_ratio = (budget_frac, budget_floor, lead_ratio)
        self.scale, self.scale_min, self.scale_max = (scale0, scale_min, scale_max)
        self.scale_up, self.scale_down = (scale_up, scale_down)
        self.prior_weight, self.kernel_h, self.kernel_slope, self.size_mix = (prior_weight, kernel_h, kernel_slope, size_mix)
        self.n_cand, self.cand_below, self.fill_iters = (n_cand, cand_below, fill_iters)
        self.min_edge, self.max_edge = (min_edge, max_edge)
        self.give_up = float(give_up)
        self.give_up_orders, self.oscale = (float(give_up_orders), 1.0)
        self.kernel_lr, self.type_mix = (float(kernel_lr), float(type_mix))
        self.pace, self.cushion_hi, self.cushion_lo = (pace, float(cushion_hi), float(cushion_lo))
        self.plan_intervals = int(plan_intervals)
        self.fill_replan = bool(fill_replan)
        self.uncap, self.uncap_n, self.uncap_max = (bool(uncap), int(uncap_n), float(uncap_max))
        self.leg_route, self.route_ord_bonus, self.route_ord_q = (bool(leg_route), float(route_ord_bonus), float(route_ord_q))
        self.route_ord_px, self.route_not_lam, self.route_not_px = (float(route_ord_px), float(route_not_lam), float(route_not_px))
        self.route_rest = float(route_rest)
        self.lead, self.lead_hi, self.lead_up, self.lead_down = (bool(lead), float(lead_hi), float(lead_up), float(lead_down))
        self.lead_smin, self.lead_smax, self.lead_cost = (float(lead_smin), float(lead_smax), float(lead_cost))
        self.lead_warm, self.elig_book = (int(lead_warm), float(elig_book))
        self.lead_rank = bool(lead_rank)
        self.be_fallback = bool(be_fallback)
        self.orders_trim, self.trim_from, self.trim_cushion = (bool(orders_trim), float(trim_from), float(trim_cushion))
        self._ot_prev, self._ot_peak, self._ot_floor = ({}, {}, None)
        self._lr_skip, self._lr_gap = ({'o': set(), 'n': set()}, {'o': {}, 'n': {}})
        self.scale_o = self.scale_n = float(scale0)
        self.leg_off = {'o': False, 'n': False}
        self.spend_o = self.spend_n = 0.0
        self.rival_edge, self._fair = ({}, {})
        self.debug = debug
        self.prods = sorted(set(RULES) | {q for t, _ in RULES.values() for q, _ in t})
        self.idx = {p: i for i, p in enumerate(self.prods)}
        self.roots = [p for p in self.prods if p not in RULES]
        ridx = {r: k for k, r in enumerate(self.roots)}
        P, R = (len(self.prods), len(self.roots))
        self.E = np.zeros((P, R))
        self.K = np.zeros(P)
        for p in self.prods:
            i = self.idx[p]
            if p in ridx:
                self.E[i, ridx[p]] = 1.0
                continue
            terms, const = RULES[p]
            self.K[i] = const
            for q, c in terms:
                self.E[i] += c * self.E[self.idx[q]]
                self.K[i] += c * self.K[self.idx[q]]
        self.is_derived = np.array([p in RULES for p in self.prods])
        self.route = self.E / np.maximum((self.E ** 2).sum(1, keepdims=True), 1e-12)
        self.ridx = np.array([self.idx[r] for r in self.roots])
        self.Li = np.full(P, 100.0)
        self.Le = np.full(P, 50.0)
        self.fee = np.full(P, 0.01)
        self.pen = np.full(P, 1.0)
        self.ext = ext
        self._build_groups()
        self._paced = None
        self._held = None
        self.rival_orders, self.rival_notional = ({}, {})
        self.v = None
        self.ent_amt = np.zeros((0, R))
        self.ent_r = np.zeros(0, dtype=np.int64)
        self.seen_intervals = set()
        self.T = n_intervals * ticks + 1 + closing_ticks
        self.closing_start = None
        self.refs = {}
        self.myquotes, self.orders, self.obs = ({}, {}, [])
        self.flow_spend = 0.0
        self.plan_pnl = 0.0
        self.my_notional, self.my_orders = (0.0, 0)
        self._plan_cache = None
        self._layout = 'ce'
        self._mu_next = None
        self._quoted_iid, self._quoted = (None, set())
        self._specs_done = False
        self.stale_guard, self.stale_sd = (bool(stale_guard), float(stale_sd))
        self.early_cut = bool(early_cut)
        self._sg_px, self._sg_v, self._sg_n = (None, -1, 0)
        self._sg_s2 = np.zeros(len(self.prods))

    def _sync(self, market):
        v = int(market.get('price_version', 0) or 0)
        if self.v is None:
            self.v = v
        elif v > self.v:
            d = v - self.v
            if self._mu_next is not None and self._held is not None:
                self.plan_pnl += float(self._held @ self._mu_next)
            self.ent_r = self.ent_r - d
            keep = self.ent_r > 0
            if not keep.all():
                self.ent_amt, self.ent_r = (self.ent_amt[keep], self.ent_r[keep])
            self.v = v
        if market.get('closing') and self.closing_start is None:
            self.closing_start = v
            self.T = v + self.closing_ticks
        if not self._specs_done:
            prods = market.get('products') or {}
            for p, i in self.idx.items():
                s = prods.get(p)
                if s:
                    le = float(s.get('max_long') or 50)
                    self.Le[i] = le
                    self.Li[i] = float(s.get('interval_max_long') or 2 * le)
                    self.fee[i] = float(s.get('fee_per_unit') or 0.0)
                    self.pen[i] = float(s.get('breach_penalty_per_unit') or 0.0)
            self._specs_done = bool(prods)
            self._build_groups()
        iid = market.get('interval_id')
        if iid and (not market.get('closing')) and (iid > self.n_intervals):
            self.n_intervals = int(iid)
            self.T = self.n_intervals * self.ticks + 1 + self.closing_ticks
        orders = market.get('active_orders') or []
        if orders and iid not in self.seen_intervals:
            self.seen_intervals.add(iid)
            prices = market['prices']
            rows = []
            for o in orders:
                self.orders[o['order_id']] = o
                t = CUSTOMER_TYPES.get(o.get('customer_id'), 0)
                i = self.idx.get(o['product_id'])
                if not t or i is None:
                    continue
                sgn = 1.0 if o['side'] == 'BUY' else -1.0
                rows.append(KAPPA * float(o['quantity']) * float(prices[o['product_id']]) * sgn * t * self.route[i])
            if rows:
                self.ent_amt = np.vstack([self.ent_amt, np.array(rows)])
                self.ent_r = np.concatenate([self.ent_r, np.full(len(rows), PUSH_LEN, dtype=np.int64)])
        if iid is not None and (not market.get('closing')):
            self.refs[iid] = dict(market['prices'])

    @staticmethod
    def _pos_key(portfolio):
        return tuple(sorted(((p, int(round(float(x)))) for p, x in (portfolio.get('positions') or {}).items())))

    def _T_eff(self, iid):
        if self.plan_intervals:
            end = self.ticks * (int(iid) + self.plan_intervals) + 1
            if end < self.T:
                return (end, True)
        return (self.T, False)

    def _checks(self):
        if self.early_cut:
            return {self.ticks * k - d for k in range(1, self.n_intervals + 1) for d in (0, 1)}
        return {self.ticks * k for k in range(1, self.n_intervals + 1)}

    def _drift(self, prices, H, gap=None):
        P = len(self.prods)
        MU = np.zeros((P, H))
        if self.use_push and len(self.ent_r) and (H > 0):
            r = np.minimum(self.ent_r, H)
            W = np.zeros((H + 1, self.ent_amt.shape[1]))
            np.add.at(W, r, self.ent_amt)
            D = np.cumsum(W[::-1], axis=0)[::-1][1:H + 1]
            MU += (D @ self.E.T).T
        term = np.zeros(P)
        if self.use_gap if gap is None else gap:
            px = np.array([float(prices[p]) for p in self.prods])
            g = self._gap_clean(px, np.where(self.is_derived, px - (self.E @ px[self.ridx] + self.K), 0.0))
            js = np.arange(1, H + 1)
            MU += g[:, None] * (self.phi ** js - self.phi ** (js - 1))[None, :]
            term = -g * self.phi ** H
        return (MU, term)
    _sdp_setup = _sdp_setup
    _new_sdp = _new_sdp
    _calib_update = _calib_update
    _calib_adopt = _calib_adopt
    _cal_bad = _cal_bad
    _gap_clean = _gap_clean
    _sdp_plan = _sdp_plan

    def _build_groups(self):
        if self.planner == 'sdp':
            self._sdp_setup()
        P = len(self.prods)
        self.groups = []
        by = {}
        for i in np.where(self.is_derived)[0]:
            by.setdefault(float(self.Li[i]), []).append(i)
        parts = [(np.where(~self.is_derived)[0], True)] + [(np.array(v), False) for _, v in sorted(by.items())]
        self.grp_of, self.row_in = (np.zeros(P, dtype=int), np.zeros(P, dtype=int))
        for g, (rows, cache) in enumerate(parts):
            M = int(self.Li[rows].max() + self.ext)
            self.groups.append({'rows': rows, 'M': M, 'xs': np.arange(-M, M + 1, dtype=float), 'cache': cache, 'ck': None})
            self.grp_of[rows], self.row_in[rows] = (g, np.arange(len(rows)))

    def _backward(self, gr, mu, term, v, keep, T=None, fake=False):
        rows, xs = (gr['rows'], gr['xs'])
        f = self.fee[rows][:, None]
        c = (self.pen[rows] * self.pen_mult)[:, None]
        Li, Le = (self.Li[rows][:, None], self.Le[rows][:, None])
        if fake:
            Le = Li
        exc_i = np.maximum(np.abs(xs)[None, :] - Li, 0.0) * c
        checks = self._checks()
        T = self.T if T is None else T
        V = _transform(-np.maximum(np.abs(xs)[None, :] - Le, 0.0) * c + term[:, None] * xs, f, -Li, Li, xs, self.flip)
        out = {T: V}
        for t in range(T - 1, v, -1):
            W = xs * mu[:, t - v][:, None] + V
            if t in checks:
                W = W - exc_i
            V = _transform(W, f, -Li, Li, xs, self.flip)
            if t in keep or t == v + 1:
                out[t] = V
        return out

    def _plan(self, market, portfolio):
        if self.planner == 'sdp':
            r = self._sdp_plan(market, portfolio)
            if r is not None:
                return r
        self._layout = 'ce'
        key = (self.v, bool(market.get('closing'))) + (self._pos_key(portfolio) if self.fill_replan else ())
        if self._plan_cache is not None and self._plan_cache[0] == key:
            return (self._plan_cache[1], self._plan_cache[2])
        v = self.v
        T, fake = self._T_eff(market.get('interval_id') or 1)
        H = max(T - v, 0)
        prices = market['prices']
        pos = portfolio.get('positions', {})
        x0 = np.round(np.array([float(pos.get(p, 0.0)) for p in self.prods]))
        iid = market.get('interval_id') or 1
        closing = bool(market.get('closing'))
        check = self.ticks * iid if not closing else None
        MU, term = self._drift(prices, H + 1)
        checks = self._checks()
        targets = np.zeros(len(self.prods), dtype=int)
        Gtab = [None] * len(self.groups)
        for g, gr in enumerate(self.groups):
            rows, xs = (gr['rows'], gr['xs'])
            mu, tm = (MU[rows], term[rows])
            tabs = {}
            if v < T:
                if gr['cache']:
                    ckey = (iid, len(self.ent_r), closing, T)
                    ck = gr['ck']
                    if ck is None or ck[0] != ckey or v + 1 not in ck[1]:
                        keep = set(range(v + 1, check + 2 if check is not None else T + 1))
                        gr['ck'] = ck = (ckey, self._backward(gr, mu, tm, v, keep, T, fake))
                    tabs = ck[1]
                else:
                    tabs = self._backward(gr, mu, tm, v, {check + 1} if check is not None else set(), T, fake)
            f = self.fee[rows][:, None]
            c = (self.pen[rows] * self.pen_mult)[:, None]
            Li, Le = (self.Li[rows], self.Le[rows])
            Vn = tabs.get(v + 1)
            if Vn is None:
                W = -np.maximum(np.abs(xs)[None, :] - (Li if fake else Le)[:, None], 0.0) * c + tm[:, None] * xs
            else:
                W = xs * mu[:, 0][:, None] + Vn
                if v in checks:
                    W = W - np.maximum(np.abs(xs)[None, :] - Li[:, None], 0.0) * c
            x = x0[rows]
            lo = np.where(x > Li, -Li, np.where(x < -Li, x, -Li))
            hi = np.where(x > Li, x, Li)
            if self.flip:
                hi = np.maximum(np.abs(x), Li)
                lo = -hi
            ok = (xs[None, :] >= lo[:, None]) & (xs[None, :] <= hi[:, None])
            dist = np.abs(xs[None, :] - x[:, None])
            val = np.where(ok, W - f * dist - 1e-09 * dist, NEG)
            targets[rows] = xs[np.argmax(val, axis=1)].astype(int)
            if check is not None and check + 1 in tabs and (check - v < mu.shape[1]):
                Gtab[g] = tabs[check + 1] + xs * mu[:, check - v][:, None]
        self._mu_next = MU[:, 0] if MU.shape[1] else np.zeros(len(self.prods))
        self._plan_cache = (key, targets, Gtab)
        return (targets, Gtab)

    def _obs_arrays(self):
        key = len(self.obs)
        if getattr(self, '_obs_key', None) == key:
            return self._obs_cache
        pr = np.array(PRIOR, dtype=float)
        pr = np.hstack([pr, np.full((len(pr), 2), np.nan)])
        if self.obs:
            on = np.array(self.obs, dtype=float)
            data = np.vstack([pr, on])
            w0 = np.concatenate([np.full(len(pr), self.prior_weight), np.ones(len(on))])
        else:
            data, w0 = (pr, np.full(len(pr), self.prior_weight))
        order = np.argsort(data[:, 1], kind='stable')
        data, w0 = (data[order], w0[order])
        self._obs_key = key
        self._obs_cache = (data[:, 0], data[:, 1], data[:, 2] > 0.5, data[:, 3], w0, data[:, 4], data[:, 5])
        return self._obs_cache

    def _survival(self, be, q, d, lr=None, ct=None):
        obe, oz, ocen, oq, w0, olr, oct_ = self._obs_arrays()
        h = self.kernel_h + self.kernel_slope * np.maximum(0.0, -be)
        W = w0[None, :] * np.exp(-0.5 * ((be[:, None] - obe[None, :]) / h[:, None]) ** 2)
        W = W * np.where(oq[None, :] == q[:, None], 1.0, self.size_mix)
        if self.kernel_lr > 0 and lr is not None:
            k = np.exp(-0.5 * ((lr[:, None] - olr[None, :]) / self.kernel_lr) ** 2)
            W = W * np.where(np.isnan(olr)[None, :], 1.0, k)
        if self.type_mix < 1 and ct is not None:
            W = W * np.where(np.isnan(oct_)[None, :] | (oct_[None, :] == ct[:, None]), 1.0, self.type_mix)
        at_risk = np.cumsum(W[:, ::-1], axis=1)[:, ::-1]
        ev = np.where(ocen[None, :], 0.0, W)
        haz = ev / np.maximum(at_risk, 1e-12)
        surv = np.cumprod(1.0 - haz, axis=1)
        idx = np.searchsorted(oz, d.ravel(), side='right').reshape(d.shape) - 1
        s = np.take_along_axis(surv, np.clip(idx, 0, surv.shape[1] - 1), axis=1)
        return np.where(idx >= 0, s, 1.0)

    def _new_interval(self, iid):
        if iid is None or iid <= 1 or iid == self._paced:
            return
        self._paced = iid
        if self.lead:
            self._lead_update(iid)
            return
        frac = (iid - 1) / float(self.n_intervals)
        budget = self.budget_frac * max(self.plan_pnl, 0.0) + self.budget_floor * frac
        best_rival = max(self.rival_notional.values()) if self.rival_notional else 0.0
        ahead = self.my_notional > self.lead_ratio * best_rival and self.my_notional > 0
        if self.give_up_orders and iid >= 3:
            best_ord = max(self.rival_orders.values()) if self.rival_orders else 0
            self.oscale = 0.0 if best_ord > self.give_up_orders * max(self.my_orders, 1e-09) else 1.0
        if self.pace == 'cushion' and iid >= 2:
            cush = []
            for mine, riv in ((float(self.my_orders), self.rival_orders), (self.my_notional, self.rival_notional)):
                below = [v for v in riv.values() if v <= mine]
                cush.append((mine - max(below)) / mine if below and mine > 0 else 1.0 if mine > 0 else 0.0)
            if min(cush) >= self.cushion_hi:
                self.scale = max(self.scale_min, self.scale * self.scale_down)
            elif min(cush) < self.cushion_lo:
                self.scale = min(self.scale_max, self.scale * self.scale_up)
            return
        if self.give_up and iid >= 3 and (best_rival > self.give_up * max(self.my_notional, 1e-09)):
            self.scale = min(self.scale, 1.0)
            return
        if self.flow_spend > budget or ahead:
            self.scale = max(self.scale_min, self.scale * self.scale_down)
        else:
            self.scale = min(self.scale_max, self.scale * self.scale_up)

    def _eligible(self):
        book = self.elig_book * max(self.plan_pnl, 0.0)
        return {r for r in set(self.rival_orders) | set(self.rival_notional) if self.rival_edge.get(r, 0.0) + book > 0}

    def _lead_update(self, iid):
        elig = self._eligible()
        ext = self.n_intervals / float(max(iid - 1, 1))
        allow = self.lead_cost * max(self.plan_pnl, 0.0) * ext
        self._lead_log = []
        for leg, mine, riv, spend in (('o', float(self.my_orders), self.rival_orders, self.spend_o), ('n', self.my_notional, self.rival_notional, self.spend_n)):
            best = max([float(v) for r, v in riv.items() if r in elig] or [0.0])
            s = self.scale_o if leg == 'o' else self.scale_n
            if self.lead_rank and iid > self.lead_warm and (mine > 0):
                cpu, skip, gap = (spend / mine, self._lr_skip[leg], self._lr_gap[leg])
                best = 0.0
                for L, r in sorted(((float(v), r) for r, v in riv.items() if r in elig and r not in skip), key=lambda t: (-t[0], t[1])):
                    if s >= self.lead_smax and r in gap and (L - mine >= gap[r] > 0):
                        skip.add(r)
                        continue
                    if cpu * max(mine, self.lead_hi * L) * ext <= allow:
                        best = L
                        break
                self._lr_gap[leg] = {r: float(v) - mine for r, v in riv.items()}
            if mine > 0 and mine > self.lead_hi * best:
                s *= self.lead_down
            else:
                s *= self.lead_up
            s = min(self.lead_smax, max(self.lead_smin, s))
            if leg == 'o':
                self.scale_o = s
            else:
                self.scale_n = s
            off = False
            if iid > self.lead_warm and mine > 0:
                proj = spend / mine * max(mine, self.lead_hi * best) * ext
                off = proj > allow
            self.leg_off[leg] = off
            self._lead_log.append((leg, mine, best, s, spend, off))
        if self.orders_trim:
            for r, v in self.rival_orders.items():
                v = float(v)
                self._ot_peak[r] = max(self._ot_peak.get(r, 0.0), v - self._ot_prev.get(r, 0.0))
                self._ot_prev[r] = v
            mine = float(self.my_orders)
            if iid > self.trim_from * self.n_intervals and mine > 0:
                if self._ot_floor is None:
                    self._ot_floor = {r for r, v in self.rival_orders.items() if float(v) <= mine}
                left = max(self.n_intervals - iid + 1, 0)
                reach = [float(self.rival_orders.get(r, 0)) + self._ot_peak.get(r, 0.0) * left for r in self._ot_floor]
                if all((x * self.trim_cushion <= mine for x in reach)):
                    self.leg_off['o'] = True

    def _bonus_parts(self, q, ref):
        so = (self.scale_o if self.lead else self.scale) * self.oscale
        sn = self.scale_n if self.lead else self.scale
        if self.lead:
            so = 0.0 if self.leg_off['o'] else so
            sn = 0.0 if self.leg_off['n'] else sn
        base_o = self.mu_order + np.where(q <= 2, self.small_bonus, 0.0)
        if self.leg_route:
            o_rt = (q <= self.route_ord_q) & (ref < self.route_ord_px)
            n_rt = ref >= self.route_not_px
            bo = so * np.where(o_rt, self.route_ord_bonus, self.route_rest * base_o)
            bn = sn * np.where(n_rt, self.route_not_lam, self.route_rest * self.lam) * q * ref
        else:
            bo = so * base_o
            bn = sn * self.lam * q * ref
        return (bo, bn)

    def _quote_all(self, orders, market, G, targets):
        prices = market['prices']
        rows = [(o, self.idx[o['product_id']], float(o['quantity'])) for o in orders if o['product_id'] in self.idx]
        if not rows or G is None or all((t is None for t in G)):
            return {}
        n = len(rows)
        pidx = np.array([r[1] for r in rows])
        q = np.array([r[2] for r in rows])
        buy = np.array([r[0]['side'] == 'BUY' for r in rows])
        dq = np.where(buy, -q, q)
        ref = np.array([float(prices[r[0]['product_id']]) for r in rows])
        lref = np.log(np.maximum(ref, 1e-09))
        ctyp = np.array([float(CUSTOMER_TYPES.get(r[0].get('customer_id'), 0)) for r in rows])
        bo = bn = None
        if self.leg_route or self.lead:
            bo, bn = self._bonus_parts(q, ref)
            bonus = bo + bn
        else:
            bonus = self.lam * self.scale * q * ref + self.scale * self.oscale * (self.mu_order + np.where(q <= 2, self.small_bonus, 0.0))
        ks = np.arange(self.n_cand) - self.cand_below
        tick = 0.01
        if self.uncap and self.uncap_n > 0:
            base = max(self.cand_below, 1) * tick
            D = np.clip(bonus / q, base, max(self.uncap_max, base))
            r = np.linspace(0.0, 1.0, self.uncap_n + 1)[1:]
            deep = -np.ceil(base * (D[:, None] / base) ** r[None, :] / tick - 1e-09)
            ks = np.hstack([np.broadcast_to(ks, (n, len(ks))), deep])
        else:
            ks = np.broadcast_to(ks, (n, len(ks)))
        groups, grp_of, row_in = (self.sgroups, self.sgrp_of, self.srow_in) if self._layout == 'sdp' else (self.groups, self.grp_of, self.row_in)
        gidx, ridx = (grp_of[pidx], row_in[pidx])
        live = np.array([G[g] is not None for g in gidx])
        exp_fill = np.zeros(len(self.prods))
        for _ in range(self.fill_iters):
            be = np.zeros(n)
            for g in set(gidx[live].tolist()):
                m = gidx == g
                M, nx = (groups[g]['M'], len(groups[g]['xs']))
                i0 = np.clip(np.round(targets[pidx[m]] + exp_fill[pidx[m]]).astype(int) + M, 0, nx - 1)
                i1 = np.clip(i0 + dq[m].astype(int), 0, nx - 1)
                be[m] = -(G[g][ridx[m], i1] - G[g][ridx[m], i0]) / q[m]
            base_px = np.where(buy, np.ceil((ref + be) / tick - 1e-09) * tick, np.floor((ref - be) / tick + 1e-09) * tick)
            px = np.where(buy[:, None], base_px[:, None] + ks * tick, base_px[:, None] - ks * tick)
            e = np.where(buy[:, None], px - ref[:, None], ref[:, None] - px)
            acc = np.clip((0.25 - e) / 0.2, 0.0, 1.0)
            win = self._survival(be, q, e - be[:, None] + 1e-09, lref, ctyp) * acc
            obj = win * ((e - be[:, None]) * q[:, None] + bonus[:, None])
            if self.be_fallback and self.lead and self.leg_route:
                fb = self.leg_off['o'] & (q <= self.route_ord_q) & (ref < self.route_ord_px) | self.leg_off['n'] & (ref >= self.route_not_px)
                if fb.any():
                    obj = np.where(fb[:, None], np.where(e - be[:, None] >= -1e-09, win * q[:, None], -1000000000.0), obj)
            obj = np.where((e >= self.min_edge) & (e <= self.max_edge) & (px > 0) & live[:, None], obj, -1000000000.0)
            k = np.argmax(obj, axis=1)
            ar = np.arange(n)
            best_obj, best_px, best_e, best_w = (obj[ar, k], px[ar, k], e[ar, k], win[ar, k])
            exp_fill = np.zeros(len(self.prods))
            np.add.at(exp_fill, pidx, np.where(best_obj > 0, best_w, 0.0) * dq)
        rev = {}
        iid = market.get('interval_id') or 0
        if self.revflip and self.flip and iid and (not market.get('closing')) and (self.v == self.ticks * iid) and (iid < self.n_intervals):
            rev = self._revflip(G, groups, gidx, ridx, live, targets, pidx, q, dq, buy, ref, lref, ctyp, bonus, ks, tick, best_obj)
        rev_row = {v[1]: v for v in rev.values()}
        quotes = {}
        for i, r in enumerate(rows):
            oid = r[0]['order_id']
            if int(pidx[i]) in rev:
                if i in rev_row:
                    _, _, px_r, e_r, be_r, _ = rev_row[i]
                    quotes[oid] = round(px_r, 2)
                    self.myquotes[oid] = (e_r, be_r, r[0]['product_id'], r[2], float(lref[i]), float(ctyp[i]), float(bo[i]) if bo is not None else 0.0, float(bn[i]) if bn is not None else 0.0)
                else:
                    quotes[oid] = None
                continue
            if best_obj[i] <= 0:
                quotes[oid] = None
                continue
            quotes[oid] = round(float(best_px[i]), 2)
            self.myquotes[oid] = (float(best_e[i]), float(be[i]), r[0]['product_id'], r[2], float(lref[i]), float(ctyp[i]), float(bo[i]) if bo is not None else 0.0, float(bn[i]) if bn is not None else 0.0)
        return quotes

    def _revflip(self, G, groups, gidx, ridx, live, targets, pidx, q, dq, buy, ref, lref, ctyp, bonus, ks, tick, best_obj):
        pick = {}
        for j in range(len(pidx)):
            k = int(pidx[j])
            t = int(targets[k])
            s = int(np.sign(t))
            if not live[j] or s == 0 or dq[j] * s >= 0:
                continue
            g, r = (int(gidx[j]), int(ridx[j]))
            M, nx = (groups[g]['M'], len(groups[g]['xs']))
            xw = -s * int(round(self.Li[k]))
            iw, iwf, it = (xw + M, xw + int(dq[j]) + M, t + M)
            if not (0 <= iwf < nx and 0 <= iw < nx and (0 <= it < nx)):
                continue
            Gr = G[g][r]
            ber = -(Gr[iwf] - Gr[iw]) / q[j]
            cost = Gr[it] - Gr[iw] + self.fee[k] * abs(t - xw)
            bp = math.ceil((ref[j] + ber) / tick - 1e-09) * tick if buy[j] else math.floor((ref[j] - ber) / tick + 1e-09) * tick
            px = bp + ks[j] * tick if buy[j] else bp - ks[j] * tick
            e = px - ref[j] if buy[j] else ref[j] - px
            acc = np.clip((0.25 - e) / 0.2, 0.0, 1.0)
            win = self._survival(np.array([ber]), q[j:j + 1], (e - ber + 1e-09)[None, :], lref[j:j + 1], ctyp[j:j + 1])[0] * acc
            obj = np.where((e >= self.min_edge) & (e <= self.max_edge) & (px > 0), win * ((e - ber) * q[j] + bonus[j]) - cost, -1000000000.0)
            a = int(np.argmax(obj))
            gain = float(obj[a] - max(best_obj[j], 0.0))
            if gain > 0 and (k not in pick or gain > pick[k][0]):
                pick[k] = (gain, j, float(px[a]), float(e[a]), float(ber), xw)
        self._rev = (self.v, {k: v[5] for k, v in pick.items()})
        return pick

    def quote(self, orders, market, portfolio):
        try:
            t0 = time.perf_counter()
            self._sync(market)
            if not orders:
                return {}
            self._new_interval(market.get('interval_id'))
            targets, G = self._plan(market, portfolio)
            iid = market.get('interval_id') or 1
            near_end = self.v >= self.ticks * iid - 1
            if iid != self._quoted_iid:
                self._quoted_iid, self._quoted = (iid, set())
            all_quoted = all((o.get('order_id') in self._quoted for o in orders))
            if not near_end and (all_quoted or self.planner == 'sdp') and (time.perf_counter() - t0 > self.plan_time_budget):
                return {}
            q = self._quote_all(orders, market, G, targets)
            self._quoted.update((oid for oid, px in q.items() if px is not None))
            if self.stale_guard:
                q = self._stale_withhold(q, orders, market, self.v >= self.ticks * iid)
            return q
        except Exception:
            if self.debug:
                raise
            return {o['order_id']: None for o in orders or []}

    def _stale_withhold(self, q, orders, market, last):
        px = market.get('prices') or {}
        v = int(market.get('price_version', 0) or 0)
        cur = np.array([float(px.get(p, np.nan)) for p in self.prods])
        if self._sg_px is not None and v > self._sg_v:
            d2 = (cur - self._sg_px) ** 2 / (v - self._sg_v)
            ok = np.isfinite(d2)
            self._sg_n += 1
            a = max(1.0 / self._sg_n, 0.005)
            self._sg_s2 = np.where(ok, self._sg_s2 + a * (np.where(ok, d2, 0.0) - self._sg_s2), self._sg_s2)
        if self._sg_px is None or v > self._sg_v:
            self._sg_px, self._sg_v = (cur, v)
        if last or not q:
            return q
        hot = (self._sg_n < 3) | (np.sqrt(self._sg_s2) > self.stale_sd)
        pid_of = {o.get('order_id'): o.get('product_id') for o in orders}
        out = dict(q)
        for oid, price in q.items():
            if price is None:
                continue
            i = self.idx.get(pid_of.get(oid))
            if i is None or hot[i]:
                out[oid] = None
        return out

    def hedge(self, market, portfolio):
        try:
            self._sync(market)
            targets, _ = self._plan(market, portfolio)
            if self.revflip and self._rev is not None and (self._rev[0] == self.v) and self._rev[1]:
                targets = targets.copy()
                for k, x in self._rev[1].items():
                    targets[k] = x
            pos = portfolio.get('positions', {})
            out = []
            for p, i in self.idx.items():
                d = int(targets[i]) - int(round(float(pos.get(p, 0.0))))
                if d:
                    out.append((p, 'BUY' if d > 0 else 'SELL', float(abs(d))))
            self._held = targets.astype(float)
            return out
        except Exception:
            if self.debug:
                raise
            return self._safe_hedge(market, portfolio)

    def _safe_hedge(self, market, portfolio):
        try:
            closing = bool(market.get('closing'))
            out = []
            for p, x in portfolio.get('positions', {}).items():
                i = self.idx.get(p)
                if i is None:
                    continue
                lim = self.Le[i] if closing else self.Li[i]
                if x > lim:
                    out.append((p, 'SELL', float(math.ceil(x - lim))))
                elif x < -lim:
                    out.append((p, 'BUY', float(math.ceil(-lim - x))))
            return out
        except Exception:
            return []

    def _fair_of(self, iid, pid):
        f = self._fair.get(iid)
        if f is None:
            refs = self.refs.get(iid)
            if refs is None:
                return None
            px = np.array([float(refs.get(p, 0.0)) for p in self.prods])
            f = self._fair[iid] = np.where(self.is_derived, self.E @ px[self.ridx] + self.K, px)
            for k in [k for k in self._fair if k < iid - 2]:
                del self._fair[k]
        i = self.idx.get(pid)
        return None if i is None else float(f[i])

    def on_customer_result(self, result):
        try:
            oid = result.get('order_id')
            mine = self.myquotes.pop(oid, None)
            iid = result.get('interval_id')
            ref = (self.refs.get(iid) or {}).get(result.get('product_id'))
            o = self.orders.pop(oid, None)
            if o is None or ref is None:
                return
            q = float(o['quantity'])
            winner, price = (result.get('winner'), result.get('price'))
            if winner is not None and price is not None:
                if result.get('traded'):
                    self.my_notional += q * float(price)
                    self.my_orders += 1
                else:
                    self.rival_notional[winner] = self.rival_notional.get(winner, 0.0) + q * float(price)
                    self.rival_orders[winner] = self.rival_orders.get(winner, 0) + 1
                    if self.lead:
                        fair = self._fair_of(iid, result.get('product_id'))
                        if fair is not None:
                            sg = 1.0 if o['side'] == 'BUY' else -1.0
                            self.rival_edge[winner] = self.rival_edge.get(winner, 0.0) + sg * q * (float(price) - fair)
            if mine is None:
                return
            e_mine, be = (mine[0], mine[1])
            if result.get('traded'):
                self.obs.append((be, e_mine - be, 1.0, q, mine[4], mine[5]))
                self.flow_spend += (be - e_mine) * q
                if self.lead:
                    cost, b_o, b_n = ((be - e_mine) * q, mine[6], mine[7])
                    sh = b_o / (b_o + b_n) if b_o + b_n > 0 else 0.5
                    self.spend_o += cost * sh
                    self.spend_n += cost * (1.0 - sh)
            elif winner is not None and price is not None:
                e_r = float(price) - ref if o['side'] == 'BUY' else ref - float(price)
                self.obs.append((be, e_r - be, 0.0, q, mine[4], mine[5]))
            else:
                self.obs.append((be, max(0.05, e_mine) - be, 1.0, q, mine[4], mine[5]))
        except Exception:
            pass
