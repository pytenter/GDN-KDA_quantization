"""Reproduce the first diagnostic before aligning the BF16 cast point."""
import service_check,instrument,sys
from ling_head import NextN
original=NextN.norm
setup=instrument.install
def load(table):
 setup(table)
 NextN.norm=original
instrument.install=load
service_check.go(sys.argv[1])
