# Menjalankan demo pemetaan

## A. Koreksi GPS 1 seed (tanpa Gazebo, sekitar 1 menit)

```bash
cd pemetaan/kode
python demo_1seed.py              # seed 1000
python demo_1seed.py --seed 1007  # seed uji lain, 1000 sampai 1029
```

Memakai rekaman terbang `data/data_acuan/log_live.jsonl` dan R di `acuan/R_final.txt`.
Kolom `acuan` adalah hasil uji akhir T = 10 s (`acuan/semua_T10.jsonl`), angkanya harus sama.

## C. Terbang live di Gazebo (Ubuntu, 4 terminal)

Perlu Gazebo Harmonic, ArduPilot SITL, plugin `ardupilot_gazebo`, dan `best.pt` di `pemetaan/yolo/`.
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

Terminal 3, YOLO dan peta pohon:

```bash
cd pemetaan/kode
AREA_SECTORS=2 python3 pipeline_sawit.py live ../yolo/best.pt --assoc-h 2.0 --min-hits 2 --min-ripe 1 --ripe-margin 0.1 --video
```

Terminal 4, misi (setelah GPS SITL siap):

```bash
cd pemetaan/simulasi
ROUTE_MODULE=route_area AREA_SECTORS=2 SPEED=2.0 python3 misi_waypoint.py
```

Selesai: Ctrl+C di terminal 3, lalu terminal 2 dan 1.
Hasil terbang ada di `pemetaan/hasil/live_<tanggal>_<jam>/`.
