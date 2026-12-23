# Run from the repository root with one of "gate", "primary" or "followup".
# No scheduler, optimizer, or weights are modified.
set -eu
source Projects/small-model-moe/code/1223_semantic_write/env.sh
case "$1" in
 gate)
   python -c 'from sources import *; p=ck("full",6000); assert p.stat().st_size==ck("full",3000).stat().st_size'
   python -u "$SX/sources.py" 02 > "$SJ/register02.log" 2>&1
   python -u "$SX/runner21.py" full:6000 questions,questions:plain:fit,questions:nocue,questions:code,questions:shuffle,real,binding > "$SJ/p0d.log" 2>&1
   python -u "$SX/behavior21.py" > "$SJ/p0dstats.log" 2>&1
   python -u "$SX/times21.py" > "$SJ/times02.log" 2>&1
   python -u "$SX/format21.py" 6000 gate > "$SJ/formatgate02.log" 2>&1
   python -u "$SX/deck21.py" full:6000 gate > "$SJ/deckgate02.log" 2>&1
   grep '^full 6000 ' "$SJ/p0dstats.log" "$SJ/deckgate02.log"
   grep '^6000 ' "$SJ/formatgate02.log"
   ;;
 primary)
   test -s "$SJ/deck_full_006000_extra_front_gate.npz"
   test -s "$SJ/p0_full_006000_questions_plain_hold.npz"
   python -u "$SX/extract21.py" full:6000 > "$SJ/extract03.log" 2>&1
   python -u "$SX/probes21.py" > "$SJ/probes03.log" 2>&1
   python -u "$SX/edits21.py" full:6000 > "$SJ/edits03.log" 2>&1
   python -u "$SX/editstats21.py" > "$SJ/editstats03.log" 2>&1
   python -u "$SX/recheck21.py" full:6000 > "$SJ/recheck02.log" 2>&1
   python -u "$SX/split21.py" 6000 > "$SJ/split02.log" 2>&1
   python -u "$SX/decompose21.py" > "$SJ/decomp02.log" 2>&1
   python -u "$SX/format21.py" 6000 action > "$SJ/format02.log" 2>&1
   python -u "$SX/deck21.py" full:6000 act > "$SJ/deck02.log" 2>&1
   python -u "$SX/interpret21.py" > "$SJ/interpret02.log" 2>&1
   grep '^6000 .*\(plain\|fill\).* correct old' "$SJ/interpret02.log"
   ;;
 followup)
   python -u "$SX/slot21.py" full:6000 > "$SJ/slot02.log" 2>&1
   python -u "$SX/slotstats.py" > "$SJ/slotstat02.log" 2>&1
   python -u "$SX/contrast21.py" full:6000 both > "$SJ/contrast02.log" 2>&1
   python -u "$SX/geom21.py" common > "$SJ/geomcommon02.log" 2>&1
   python -u "$SX/context21.py" 6000 > "$SJ/ctx02.log" 2>&1
   python -u "$SX/shares21.py" full 6000 > "$SJ/shares03.log" 2>&1
   python -u "$SX/dose21.py" full 6000 > "$SJ/dose03.log" 2>&1
   tail -5 "$SJ/dose03.log"
   ;;
 *) echo 'Use gate, primary, or followup';exit 2;;
esac
