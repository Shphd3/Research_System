set -e
source Projects/small-model-moe/code/1222_loop_evidence/env.sh
for case in base-15259 base-30518 nomix-30518;do
  if [ "$case" != base-15259 ];then
    python -u "$EV_CODE/fit.py" "$case" > "$EV_OUT/${case}_fit.log" 2>&1
  fi
  for split in hold news;do
    if [ "$case" = nomix-30518 ] && [ "$split" = news ];then continue;fi
    option=short
    if [ "$split" = hold ];then option=full; fi
    python -u "$EV_CODE/store.py" "$case" "$split" "$option" > "$EV_OUT/${case}_store_${split}.log" 2>&1
    python "$EV_CODE/analysis16.py" "$case" "$split"
  done
done
