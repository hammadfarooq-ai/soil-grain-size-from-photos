import json,sys
def mk(cells,out):
    nb={"cells":[{"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":c} for c in cells],
        "metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},"language_info":{"name":"python"}},
        "nbformat":4,"nbformat_minor":4}
    json.dump(nb,open(out,'w'),indent=1)
if __name__=='__main__':
    # usage: mknb.py out.ipynb file1.py file2.py ...  (each py = one cell)
    mk([open(f).read() for f in sys.argv[2:]], sys.argv[1])
