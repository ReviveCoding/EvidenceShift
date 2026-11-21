from paths_es import *
import shutil
import dispatch,followup_dispatch
def main():
    dest=out('dispatch')
    dispatch.OUT=dest;dispatch.PAR={**dispatch.PAR,'seed':960812};dispatch.main()
    # Original screen additionally checks a hash; make and checksum a separate configuration.
    home=dest/'screen_config';(home/'config').mkdir(exist_ok=True,parents=True)
    src=BASE/'es3_run/config/followup.json';obj=json.loads(src.read_text())
    obj['dispatch']['fresh_seed']=960812;write(home/'config/followup.json',obj)
    write(home/'config/followup_lock.json',{'sha256':sha(home/'config/followup.json')})
    followup_dispatch.HOME=home;followup_dispatch.F=dest;followup_dispatch.main()
if __name__=='__main__':main()
