from .AB import ABLoss
from .AT import Attention
from .CC import Correlation
from .FitNet import HintLoss
from .FSP import FSP
from .FT import FactorTransfer
from .KD import DistillKL
from .KDSVD import KDSVD
from .NST import NSTLoss
from .PKT import PKT
from .RKD import RKDLoss
from .SP import Similarity
from .VID import VIDLoss
# Add UAKD import
from .UAKD import UAKD, UAKDConfig
from .LUD import LUD
from .TFIDFWeightedKD import TFIDFWeightedKD
from .CurriculumKD import TFIDFCurriculumKD
from .DML import DMLLoss

distill_dict = {
    'kd': DistillKL,
    'hint': HintLoss,
    'attention': Attention,
    'similarity': Similarity,
    'correlation': Correlation,
    'vid': VIDLoss,
    #'crd': CRDLoss,
    'kdsvd': KDSVD,
    'fsp': FSP,
    'rkd': RKDLoss,
    'pkt': PKT,
    'abound': ABLoss,
    'factor': FactorTransfer,
    'nst': NSTLoss,
    'uakd': UAKD,
    'tfidf_curriculum': TFIDFCurriculumKD,
}
