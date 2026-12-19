from panels import prepare, HERE, BASE
from prefix_data import make

SEEDS={'dev':range(821601,821602),'confirm':range(822001,822017)}
CASES=('rewire','same')

if __name__=='__main__':
    prepare('budget_inputs',SEEDS,CASES,make,
            [__file__,HERE/'prefix_data.py',HERE/'panels.py',BASE/'stress_data.py'])
