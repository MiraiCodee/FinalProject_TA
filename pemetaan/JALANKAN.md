# Menjalankan demo pemetaan

## A. Koreksi GPS 1 seed (tanpa Gazebo, sekitar 1 menit)

```bash
cd pemetaan/botsort
python demo_1seed.py              # seed 1000
python demo_1seed.py --seed 1007  # seed uji lain, 1000 sampai 1029
```

Rekaman `data/data_acuan/` (27 Des 2026), pelacak BoT-SORT, R di `acuan/R_final.txt`.
Kolom `acuan` adalah hasil uji akhir T = 10 s (`acuan/semua_T10.jsonl`), angkanya harus sama.

## C. Terbang live di Gazebo (Ubuntu, 4 terminal)

Perlu Gazebo Harmonic, ArduPilot SITL, plugin `ardupilot_gazebo`, dan Ultralytics 8.4.172.
Tekstur tandan tidak disertakan, letakkan sendiri di `simulasi/gazebo/models/*/materials/textures/`.

Terminal 1, Gazebo:

```bash
cd pemetaan/simulasi/gazebo
export GZ_VERSION=harmonic
export GZ_SIM_SYSTEM_PLUGIN_PATH=$HOME/ardupilot_gazebo/build:$GZ_SIM_SYSTEM_PLUGIN_PATH
export GZ_SIM_RESOURCE_PATH=$HOME/ardupilot_gazebo/models:$PWD:$PWD/models:$GZ_SIM_RESOURCE_PATH
gz sim -v4 -r sawit_2x2.sdf
```

Terminal 2, ArduPilot SITL (setelah kebun tampil):

```bash
cd pemetaan/simulasi
LOC=$(python3 -c "import json, route_sector0 as R; o=json.load(open('../data/geo_origin.json')); K=111320.0; x,y=R.SPAWN; print('%.8f,%.8f,584,0' % (o['lat']+y/K, o['lon']+x/(K*o['coslat'])))")
cd ~/ardupilot
./Tools/autotest/sim_vehicle.py -v ArduCopter -f gazebo-iris --model JSON --console -N -l $LOC --out=udp:127.0.0.1:14560
```

Terminal 3, YOLO, BoT-SORT, dan peta pohon:

```bash
bash pemetaan/botsort/tab3_botsort.sh cek   # sekali, cek tanpa Gazebo
bash pemetaan/botsort/tab3_botsort.sh
```

Terminal 4, misi (setelah GPS SITL siap):

```bash
cd pemetaan/simulasi
ROUTE_MODULE=route_area AREA_SECTORS=2 SPEED=2.0 python3 misi_waypoint.py
```

Selesai: Ctrl+C di terminal 3, lalu terminal 2 dan 1.
Hasil terbang ada di `pemetaan/hasil/live_botsort_<tanggal>_<jam>/`. Potong dulu dengan `botsort/potong_log.py` sebelum diuji.
