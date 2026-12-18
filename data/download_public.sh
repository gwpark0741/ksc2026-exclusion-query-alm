#!/usr/bin/env bash
# Download the public isolated-source corpora used for the synthetic training pool (about 38 GB)
# and verify their MD5 checksums. Usage: bash data/download_public.sh [TARGET_DIR]
# URMP requires a (free) Dryad login and is not downloaded here; see data/README.md.
set -euo pipefail
root=${1:-data/raw}
fetch() {  # dataset file md5 url
  mkdir -p "$root/$1"
  local path="$root/$1/$2"
  [[ -f $path ]] || curl -L --fail --retry 5 -o "$path" "$4"
  echo "$3  $path" | md5sum -c -
}
zen() { echo "https://zenodo.org/api/records/$1/files/$2/content"; }
fetch vctk VCTK-Corpus-0.92.zip 8a6ba2946b36fcbef0212cad601f4bfa \
  https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content
fetch vivae VIVAE.zip 62383077641fa90f5545e38d7f268e02 "$(zen 4066235 VIVAE.zip)"
fetch guitarset audio_mono-mic.zip 275966d6610ac34999b58426beb119c3 "$(zen 3371780 audio_mono-mic.zip)"
fetch guitarset annotation.zip b39b78e63d3446f2e54ddb7a54df9b10 "$(zen 3371780 annotation.zip)"
fetch medley_solos_db Medley-solos-DB_metadata.csv fda6a589c56785f2195c9227809c521a "$(zen 3464194 Medley-solos-DB_metadata.csv)"
fetch medley_solos_db Medley-solos-DB.tar.gz f5facf398793ef5c1f80c013afdf3e5f "$(zen 3464194 Medley-solos-DB.tar.gz)"
fetch fsd50k_eval FSD50K.eval_audio.z01 3090670eaeecc013ca1ff84fe4442aeb "$(zen 4060432 FSD50K.eval_audio.z01)"
fetch fsd50k_eval FSD50K.eval_audio.zip 6fa47636c3a3ad5c7dfeba99f2637982 "$(zen 4060432 FSD50K.eval_audio.zip)"
echo "URMP: download Dataset.tar.gz (md5 8452b1a734fad6f3c10bd19940bc09b4) from https://doi.org/10.5061/dryad.ng3r749 into $root/urmp/"
