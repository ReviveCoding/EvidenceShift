from release_run import *
def nonpoint(tag):
 if tag=='nasa':
  wait(OUT/'nasa_extras.pkl');wait(LO/'band_es.joblib');wait(OUT/'nasa_electro_checks.csv')
  mainprocess('nasa_sibling','sibling.py','nasa')
  mainprocess('nasa_scores','metrics.py','nasa','score','bandmetrics')
  mainprocess('nasa_sibling_stats','supplement.py','nasa','sibling')
 else:
  wait(H/'external_lock.json');wait(OUT/'external_base.pkl')
  mainprocess('stress_external','stress.py','external')
 wait(OUT/(tag+'_bands_es.pkl'));wait(OUT/'stress'/(tag+'_block60.pkl'))
 mainprocess(tag+'_stress_moments','candidate_moments.py',tag)
 mainprocess(tag+'_stress_stats','supplement.py',tag,'stress','meta')
 mainprocess(tag+'_integrity','audit.py',tag)
 print(tag,'finished',flush=True)
if __name__=='__main__':nonpoint(sys.argv[1])
