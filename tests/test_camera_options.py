"""Phase-1 configuration, real video I/O and association tests (no model weights)."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
from tempfile import TemporaryDirectory
from unittest.mock import patch
from dataclasses import replace
from contextlib import ExitStack
import json
import shutil
import subprocess
import sys
import unittest
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mtmc_fall.camera_config import CameraSpec, load_run_config, resolve_cameras
from mtmc_fall.calibration import CameraCalibration
from mtmc_fall.video import MultiVideoReader
from mtmc_fall.tracking import TrackingAdapter, load_tracker
from mtmc_fall.contracts import SequenceCollector
from mtmc_fall.initial_history import InitialPoseHistory
from mtmc_fall.pipeline import OfflineConfig, run_offline
from mtmc_fall.fall import select_camera_results

LEGACY = load_tracker(ROOT)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def camera(cam=9, enabled=True, calibration=None):
    return dict(camera_id=cam, enabled=enabled, source=f'videos/c{cam}.mp4', calibration=calibration)


def config_file(directory, cameras, **extra):
    path = directory / 'run.json'
    save_json(path, dict(schema_version='mtmc-cameras/1', cameras=cameras, **extra))
    return path


def calibrated_spec(directory, cam, original_cam=1):
    data = json.loads((ROOT / f'config/calibration/camera{original_cam}.json').read_text())
    data['camera_id'] = cam
    path = directory / f'calibration{cam}.json'
    save_json(path, data)
    return CameraSpec(cam, directory / f'c{cam}.mp4', path)


def trace(ids=(1, 2), use_world=True):
    manager = LEGACY.GlobalTracker(LEGACY.Config(), camera_ids=ids, use_world=use_world)
    buffer = LEGACY.FixedLagBuffer(.3, 30)
    history = InitialPoseHistory(30)
    adapter = object.__new__(TrackingAdapter)
    adapter.pending, adapter.initial_history = {}, history
    output, published = [], []
    def emit(item):
        packet, poses, lag, tail = adapter._convert(item)
        output.append((packet.sequence, [(p.camera_id, p.global_id, p.local_id) for p in poses], lag, tail))
        published.extend(poses)
    with patch.object(manager, 'pair_cost', wraps=manager.pair_cost) as pair_cost:
        for f in range(80):
            rows = {}
            for cam in ids:
                # Same local key before/after a two-frame detection gap.
                rows[cam] = [] if f in (30, 31) else [LEGACY.Observation(cam, f, f/30,
                    np.array([130., 100., 180., 300.]), .9, .9, .9,
                    np.array([1., 2.]) if use_world else None,
                    feature=np.array([1., 0., 0., 0.]), local_id=7, detector_index=0)]
            packet = LEGACY.Packet(f, f/30, {}, {c:f for c in ids}, {c:f/30 for c in ids},
                                   {c:True for c in ids}, rows)
            adapter.pending[f] = {c:(np.full((1,17,2),110.,np.float32),
                                         np.full((1,17),.9,np.float32)) for c in ids}
            buffer.push(packet)
            while buffer.ready(): emit(buffer.pop(manager))
        while buffer.packets: emit(buffer.pop(manager, flush=True))
        calls = pair_cost.call_count
    collector = SequenceCollector(30)
    history.populate_collector(collector, published, 80)
    return output, collector.finish(), manager, calls, history


class CameraOptionsTests(unittest.TestCase):
    def test_single_disabled_camera_and_root_relative_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = config_file(root, [camera(42), dict(camera_id=2, enabled=False)])
            cfg = load_run_config(path, root)
            self.assertEqual([c.camera_id for c in cfg.cameras], [42])
            self.assertEqual(cfg.videos, (root/'videos/c42.mp4',))
            self.assertIsNone(cfg.cameras[0].calibration)

    def test_order_is_independent_of_config_list_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [camera(42, calibration='cal42.json'), camera(7, calibration='cal7.json')]
            a = load_run_config(config_file(root, entries), root)
            b = load_run_config(config_file(root, entries[::-1]), root)
            self.assertEqual(a, b)
            self.assertEqual([c.camera_id for c in a.cameras], [7,42])

    def test_invalid_camera_counts_ids_and_types_rejected(self):
        cases = [[], [camera(enabled=False)], [camera(i,calibration='cal.json') for i in (1,2,3)],
                 [camera(1),camera(1)], [camera(True)], [camera(0)], [camera(-1)],
                 [camera('1')], [camera(enabled='false')], [camera(1),camera(2)],
                 [dict(camera(1), unexpected=1)]]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for entries in cases:
                with self.subTest(entries=entries), self.assertRaises(ValueError):
                    load_run_config(config_file(root, entries), root)

    def test_invalid_runtime_and_duplicate_source_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for runtime in ({'write_video':'false'}, {'imgsz':True}, {'imgsz':12},
                            {'display_width':1279}, {'device':'cuda:abc'}, {'typo':1}):
                with self.subTest(runtime=runtime), self.assertRaises(ValueError):
                    load_run_config(config_file(root,[camera()], runtime=runtime),root)
            entries = [camera(1,calibration='a'),dict(camera(2,calibration='b'),source='videos/c1.mp4')]
            with self.assertRaises(ValueError):
                load_run_config(config_file(root,entries),root)

    def test_legacy_python_api_and_explicit_mismatch(self):
        cfg = OfflineConfig(ROOT, (ROOT/'a.mp4', ROOT/'b.mp4'), ROOT/'y.pt', ROOT/'r.pt', ROOT/'out')
        self.assertEqual([c.camera_id for c in resolve_cameras(cfg)], [1,2])
        cfg = replace(cfg, cameras=(CameraSpec(9,ROOT/'other.mp4'),))
        with self.assertRaises(ValueError): resolve_cameras(cfg)

    def test_default_calibrations_equal_original_homographies(self):
        specs = [CameraSpec(i,ROOT/f'{i}.mp4',ROOT/f'config/calibration/camera{i}.json') for i in (1,2)]
        new, old = CameraCalibration(specs), LEGACY.Calibration()
        for cam in (1,2):
            np.testing.assert_array_equal(new.h[cam],old.h[cam])
            for point in ([353,389],[600,600],[900,450]):
                np.testing.assert_array_equal(new.project(cam,point,(1280,720)),old.project(cam,point,(1280,720)))

    def test_uncalibrated_single_has_no_world_coordinate(self):
        cal = CameraCalibration([CameraSpec(42,ROOT/'a.mp4')])
        self.assertFalse(cal.use_world)
        self.assertIsNone(cal.project(42,[400,300],(640,480)))
        cal.check_size(42,(640,480))

    def test_calibration_id_frame_size_and_world_frame_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a,b = calibrated_spec(root,7,1),calibrated_spec(root,42,2)
            cal = CameraCalibration([b,a])
            with self.assertRaises(ValueError): cal.check_size(7,(640,480))
            raw = json.loads(b.calibration.read_text())
            raw['world_frame']='different_room';save_json(b.calibration,raw)
            with self.assertRaises(ValueError): CameraCalibration([a,b])
            raw['world_frame']='recorded_room_floor';raw['camera_id']=999;save_json(b.calibration,raw)
            with self.assertRaises(ValueError): CameraCalibration([b])
            raw['camera_id']=42;raw['image_points']=[[1,1],[2,2],[3,3],[4,4]];save_json(b.calibration,raw)
            with self.assertRaises(ValueError): CameraCalibration([b])

    def test_single_keeps_gid_restores_prefix_and_never_compares_cameras(self):
        out, seq, manager, calls, history = trace((42,),False)
        self.assertEqual(calls,0)
        self.assertEqual({p.global_id for s in seq for p in s.poses},{1})
        self.assertEqual(len(seq),1)
        self.assertEqual(seq[0].name,'g1_c42_f0')
        self.assertEqual(len(seq[0].poses),80)
        self.assertEqual([p.frame_index for p in history.restored],[0,1,2])
        self.assertTrue(all(not v.positions for v in manager.identities.values()))
        self.assertEqual(out[30][1],[])
        self.assertTrue(seq[0].poses[30].interpolated)

    def test_calibrated_single_uses_floor_and_no_cross_camera_cost(self):
        _,seq,manager,calls,_ = trace((9,),True)
        self.assertEqual(calls,0)
        self.assertEqual(len(seq),1)
        self.assertIn(9,manager.identities[1].positions)

    def test_arbitrary_two_camera_ids_preserve_decisions(self):
        baseline = trace((1,2),True)[0]
        mapped = trace((42,7),True)[0]
        mapping={7:1,42:2}
        mapped=[(f,[(mapping[c],g,l) for c,g,l in rows],lag,tail) for f,rows,lag,tail in mapped]
        self.assertEqual(mapped,baseline)

    def test_uncalibrated_different_local_identity_cannot_claim_old_gid(self):
        _,_,manager,_,_ = trace((42,),False)
        obs=LEGACY.Observation(42,80,80/30,np.array([130.,100.,180.,300.]),.9,.9,.9,None,
            feature=np.array([1.,0.,0.,0.]),local_id=99,detector_index=0)
        packet=LEGACY.Packet(80,80/30,{}, {42:80},{42:80/30},{42:True},{42:[obs]})
        d=LEGACY.describe(obs,[packet],manager.cfg)
        self.assertTrue(np.isinf(manager.identity_cost([d],manager.identities[1],80/30)))

    def test_global_tracker_rejects_three_or_uncalibrated_pair(self):
        with self.assertRaises(ValueError): LEGACY.GlobalTracker(LEGACY.Config(),camera_ids=(1,2,3))
        with self.assertRaises(ValueError): LEGACY.GlobalTracker(LEGACY.Config(),use_world=False)

    def test_risk_selection_accepts_arbitrary_camera_ids(self):
        rows=[dict(frame_index=70,timestamp=70/30,global_id=1,camera_id=cam,label=label,
                   status='ok',probabilities=[1,0,0],decision_frame=63,
                   pose_quality=dict(valid_joint_ratio=q,mean_joint_confidence=q))
              for cam,label,q in [(42,'Danger',.8),(7,'Normal',.9)]]
        self.assertEqual(select_camera_results(rows)[0]['selected_camera_id'],7)

    def test_reader_ids_order_frames_and_single_source(self):
        from test_mtmct_integration import FakeCV2
        for sources in ({42:'1'}, {42:'2',7:'1'}):
            fake=FakeCV2()
            reader=MultiVideoReader(sources,SimpleNamespace,cv2_module=fake)
            self.assertEqual(reader.camera_ids,tuple(sorted(sources)))
            for f in range(3):
                packet=reader.next()
                self.assertEqual(set(packet.frames),set(sources))
                self.assertEqual(packet.indices,{cam:f for cam in sources})
                self.assertTrue(all(np.all(x==f) for x in packet.frames.values()))
            self.assertIsNone(reader.next());reader.close()
            self.assertTrue(all(c.closed for c in fake.caps))

    def test_reader_metadata_mismatch_closes_every_source(self):
        from test_mtmct_integration import FakeCV2
        fake=FakeCV2(fps=(24,30))
        with self.assertRaises(ValueError):
            MultiVideoReader({7:'1',42:'2'},SimpleNamespace,cv2_module=fake)
        self.assertTrue(all(c.closed for c in fake.caps))


class ArrayTensor:
    def __init__(self,x):self.x=np.asarray(x,np.float32)
    def cpu(self):return self
    def numpy(self):return self.x


class Boxes:
    def __init__(self,x):self.xyxy=ArrayTensor(x);self.conf=ArrayTensor([.95]*len(x))
    def __len__(self):return len(self.conf.x)


class PipelineWiringTests(unittest.TestCase):
    def run_wiring(self,ids,calibrated,empty=False):
        """Real I/O, detector row plumbing, GID, history, timelines and video writer.

        AI models and local tracker updates are deterministic substitutes; this
        test does NOT measure actual model accuracy or GPU performance.
        """
        with TemporaryDirectory() as tmp:
            root=Path(tmp);n=80;fps=30
            raw=json.loads((ROOT/'config/module_config.json').read_text())
            save_json(root/'config/module_config.json',raw)
            shutil.copy(ROOT/'mtmct_delayed_realtime_v4-2-2.py',root/'mtmct_delayed_realtime_v4-2-2.py')
            for name in list(raw['paths'].values())+['weights/osnet.pth']:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fake-test-weight')
            specs=[]
            for i,cam in enumerate(sorted(ids),1):
                spec=calibrated_spec(root,cam,i) if calibrated else CameraSpec(cam,root/f'c{cam}.mp4')
                specs.append(spec)
                writer=LEGACY.make_writer(spec.source,fps,(1280,720))
                for f in range(n):writer.write(np.full((720,1280,3),20+i,np.uint8))
                writer.release()
            cal=CameraCalibration(specs)
            boxes={}
            for c in specs:
                if calibrated:
                    x,y=cv2.perspectiveTransform(np.array([[[3.,1.]]]),np.linalg.inv(cal.h[c.camera_id])).reshape(2)
                else:x,y=640.,600.
                boxes[c.camera_id]=np.array([[x-40,y-220,x+40,y]],np.float32)
            batches=[]
            class Model:
                task='pose'
                def predict(self,source,**kwargs):
                    batches.append(len(source))
                    results=[]
                    for cam,frame in zip(sorted(ids),source):
                        b=boxes[cam] if not empty else np.empty((0,4))
                        xy=np.full((len(b),17,2),200.,np.float32)
                        results.append(SimpleNamespace(boxes=Boxes(b),keypoints=SimpleNamespace(
                            xy=ArrayTensor(xy),conf=ArrayTensor(np.full((len(b),17),.9)))))
                    return results
            class Encoder:
                def encode(self,crops):return [np.array([1.,0.,0.,0.]) for _ in crops]
            class Lifter:
                receptive_field=243
                def __init__(self,*a,**kw):pass
                def lift(self,xy,w,h):return np.zeros((len(xy),17,3),np.float32)
            class Engine:
                config=raw
                def __init__(self,*a,**kw):pass
                def infer_skeleton_sequence(self,skel,**kwargs):
                    windows=[dict(window_start=s,window_end=s+63,label='Danger',status='ok',
                                  probabilities=[0.,0.,1.]) for s in range(0,len(skel)-63,16)]
                    result=dict(frame_count=len(skel),fps=fps,tcn=[],stds=[],dbn=windows)
                    return SimpleNamespace(to_dict=lambda:result)
            def local_update(tracker,rows,frame):
                for obs in rows:obs.local_id=7;obs.local_confirmed=True
                return rows
            modules={name:ModuleType(name) for name in ('torch','ultralytics','ultralytics.cfg',
                     'preprocessing.videopose3d','runtime.engine')}
            modules['torch'].set_num_threads=lambda n:None
            modules['torch'].cuda=SimpleNamespace(is_available=lambda:False)
            modules['ultralytics'].YOLO=lambda *a:Model()
            modules['ultralytics.cfg'].DEFAULT_CFG_DICT={}
            modules['preprocessing.videopose3d'].VideoPose3DLifter=Lifter
            modules['runtime.engine'].FallRiskInferenceEngine=Engine
            cfg=OfflineConfig(root,tuple(c.source for c in specs),root/raw['paths']['yolo_weights'],
                root/'weights/osnet.pth',root/'outputs',display_width=320,cameras=tuple(specs))
            with ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules,modules))
                stack.enter_context(patch('mtmc_fall.pipeline.verify_environment',return_value={'test':'synthetic'}))
                stack.enter_context(patch('runtime.environment_contract.verify_preprocessing_environment',return_value={'test':'synthetic'}))
                stack.enter_context(patch('mtmc_fall.pipeline.load_tracker',return_value=LEGACY))
                stack.enter_context(patch.object(LEGACY,'prepare_weights',return_value=(cfg.reid_weights,None)))
                stack.enter_context(patch.object(LEGACY,'FeatureEncoder',return_value=Encoder()))
                stack.enter_context(patch.object(LEGACY,'make_local_tracker',side_effect=lambda *a:SimpleNamespace(
                    tracked_stracks=[],lost_stracks=[],frame_id=0,duplicate_detections_removed=0)))
                stack.enter_context(patch.object(LEGACY,'local_update',side_effect=local_update))
                out=run_offline(cfg)
            summary=json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['status'],'ok')
            self.assertEqual(summary['camera_count'],len(ids))
            self.assertEqual(set(summary['videos']),{str(c) for c in ids})
            self.assertEqual(batches,[len(ids)]*n)
            tracking=[json.loads(x) for x in (out/'tracked_poses.jsonl').read_text().splitlines()]
            self.assertEqual([r['frame_index'] for r in tracking],list(range(n)))
            cap=cv2.VideoCapture(str(out/'combined_fall.mp4'));count=0
            while True:
                ok,frame=cap.read()
                if not ok:break
                count+=1;self.assertEqual(frame.shape[1],320*len(ids))
            cap.release();self.assertEqual(count,n)
            if empty:
                self.assertEqual(summary['sequences'],0)
                self.assertEqual(summary['initial_pose_history']['restored_poses'],0)
                self.assertEqual((out/'risks.jsonl').read_text(),'')
            else:
                self.assertEqual(summary['global_ids'],[1])
                self.assertEqual(summary['sequences'],len(ids))
                self.assertEqual(summary['initial_pose_history']['restored_poses'],3*len(ids))
                self.assertTrue(all(not r['poses'] for r in tracking[:3]))
                saved=list((out/'sequences').glob('*.json'))
                self.assertTrue(all(json.loads(p.read_text())['source_start_frame']==0 for p in saved))
                risks=[json.loads(x) for x in (out/'risks.jsonl').read_text().splitlines()]
                self.assertEqual(next(r['frame_index'] for r in risks if r['status']=='ok'),63)
            # The CLI metadata check does not need installed inference libraries.
            entries=[dict(camera_id=c.camera_id,enabled=True,source=str(c.source),
                          calibration=None if c.calibration is None else str(c.calibration)) for c in specs]
            conf=config_file(root,entries)
            process=subprocess.run([sys.executable,str(ROOT/'run_mtmct_fall.py'),'--config',str(conf),'--check-config'],
                                   capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr)
            self.assertEqual(json.loads(process.stdout)['camera_ids'],sorted(ids))

    def test_single_uncalibrated_full_wiring(self):self.run_wiring((42,),False)
    def test_single_calibrated_full_wiring(self):self.run_wiring((7,),True)
    def test_pair_full_wiring(self):self.run_wiring((42,7),True)
    def test_empty_single_full_wiring(self):self.run_wiring((42,),False,empty=True)


if __name__=='__main__':unittest.main()
