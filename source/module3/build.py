import sys, os
sys.path.insert(0, '/home/user/shared'); sys.path.insert(0, os.path.dirname(__file__))
from build_common import build
from pages_a import PAGES as A
from pages_b import PAGES as B
build(os.path.join(os.path.dirname(__file__), '..'), A + B, 'Module 3: Neural networks', ['lab.js', 'nn.js', 'nnlab.js'])
