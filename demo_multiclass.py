"""Run the three-class demonstration (class 2 is absent from bootstrap)."""
from demo import run,save
import json
if __name__=='__main__':
    r=run(gamma=6,multiclass=True); save(r,'example_output/multiclass'); print(json.dumps(r['summary'],indent=2))
