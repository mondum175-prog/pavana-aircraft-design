import hashlib,json,sqlite3,sys,tempfile,unittest,zipfile
from unittest.mock import patch
from pathlib import Path
import lab_publish
from lab_publish import continuous_records,campaign_progress,clean,worker_alive,current_benchmark_met,benchmark_metadata

class SnapshotSizeTests(unittest.TestCase):
    def data(self,rows):
        return {'summary':{'records':len(rows),'nativeCalls':123456,'verified':0},
                'candidates':rows,'families':[{'id':'PS-TW01','records':len(rows)}],
                'fleetCatalog':[{'id':f'F{i}','name':'Preserved catalog entry','enabled':True} for i in range(132)],
                'notes':['Original engineering caveat'],'benchmark':{'targetKg':14750}}
    def wire(self,data):
        serialized=json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False)
        return json.dumps({'dataJson':serialized},separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
    def test_large_campaign_preserves_newest_rows_and_all_aggregate_metadata(self):
        rows=[{'id':f'newest-{i:05d}','reason':'翼航🛩 "quoted" \\ evidence '*30} for i in range(10000)]
        source=self.data(rows);original=json.dumps(source)
        result=lab_publish.bound_snapshot(source);shown=len(result['candidates'])
        self.assertGreater(shown,0);self.assertLess(shown,5000)
        self.assertEqual(result['candidates'],rows[:shown])
        self.assertLessEqual(len(self.wire(result)),1536*1024)
        for name in ('summary','families','fleetCatalog','benchmark'):
            self.assertEqual(result[name],source[name])
        self.assertEqual(result['notes'][:-1],source['notes'])
        self.assertIn(f'Showing {shown} of 10000 records.',result['notes'][-1])
        self.assertEqual(json.dumps(source),original)
    def test_exact_utf8_wire_boundary_includes_nested_json_escaping(self):
        source=self.data([{'id':i,'reason':'翼"\\\n'*100} for i in range(10)])
        two=lab_publish.bound_snapshot(source,max_rows=2)
        limit=len(self.wire(two))
        result=lab_publish.bound_snapshot(source,max_bytes=limit)
        self.assertEqual(result['candidates'],source['candidates'][:2])
        self.assertEqual(len(self.wire(result)),limit)
        smaller=lab_publish.bound_snapshot(source,max_bytes=limit-1)
        self.assertEqual(len(smaller['candidates']),1)
    def test_small_rows_still_respect_count_cap_and_accurate_note(self):
        source=self.data([{'id':i} for i in range(6000)])
        result=lab_publish.bound_snapshot(source)
        self.assertEqual(len(result['candidates']),5000)
        self.assertEqual(result['summary']['records'],6000)
        self.assertIn('Showing 5000 of 6000 records.',result['notes'][-1])
    def test_metadata_overflow_is_explicit_and_never_truncates_catalog(self):
        source=self.data([{'id':'newest'}]);source['fleetCatalog'][0]['name']='翼'*3000
        original=json.dumps(source)
        with self.assertRaisesRegex(ValueError,r'Snapshot metadata alone requires \d+ UTF-8 wire bytes, exceeding the 1000-byte limit'):
            lab_publish.bound_snapshot(source,max_bytes=1000)
        self.assertEqual(json.dumps(source),original)
    def test_oversized_progress_envelope_is_rejected_before_network_request(self):
        body={'schema':1,'kind':'snapshot','dataJson':'{}','progress':{'catalog':['🛩'*(600*1024)]}}
        with patch('lab_publish.urllib.request.urlopen') as network:
            with self.assertRaisesRegex(ValueError,r'Publisher request requires \d+ UTF-8 bytes, exceeding the 2097152-byte API limit'):
                lab_publish.post('https://example.invalid','synthetic-test-key',body)
        network.assert_not_called()

class ContinuousFeedTests(unittest.TestCase):
    def make(self,folder):
        (folder/'records').mkdir()
        record={'candidate':{'tag':'A-000017','design':'A','round':1,'candidate_sha256':'a'*64},
                'verdict':{'feasible':False,'benchmark_reached':False},'conditional_burned_block_fuel_kg':17500,
                'coarse_native_calls':3,'refinement_blocker':'Finer grid failed','completed_utc':'2026-11-09T06:00:00Z'}
        raw=json.dumps(record).encode();(folder/'records/A.json').write_bytes(raw)
        db=sqlite3.connect(folder/'campaign.sqlite3')
        db.execute('CREATE TABLE candidates (slot INTEGER,status TEXT,candidate_sha256 TEXT,record_path TEXT,record_sha256 TEXT)')
        db.execute('INSERT INTO candidates VALUES (0,?,?,?,?)',('completed','a'*64,'records/A.json',hashlib.sha256(raw).hexdigest()))
        db.commit();db.close()
    def test_committed_results_keep_unverified_fuel_unverified(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.make(root);r=continuous_records(root)[0]
            self.assertEqual(r['family'],'MK-II-A');self.assertEqual(r['fuelKg'],17500)
            self.assertFalse(r['verified']);self.assertFalse(r['benchmarkMet'])
            self.assertNotIn(str(root),json.dumps(r))
    def test_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.make(root);(root/'records/A.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'checksum'):continuous_records(root)
    def test_feasible_only_cached_claim_requires_current_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.make(root);p=root/'records/A.json';r=json.loads(p.read_text())
            r['verdict'].update(feasible=True,benchmark_reached=False,requirement_version='3.1.0')
            raw=json.dumps(r).encode();p.write_bytes(raw)
            db=sqlite3.connect(root/'campaign.sqlite3')
            db.execute('UPDATE candidates SET record_sha256=?',(hashlib.sha256(raw).hexdigest(),));db.commit();db.close()
            with patch('lab_publish.recheck_published_benchmark',side_effect=ValueError('External evidence changed')) as check:
                result=continuous_records(root,'3.1.0')[0]
            check.assert_called_once();self.assertFalse(result['verified']);self.assertFalse(result['benchmarkMet'])
    def test_progress_sanitizes_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'status.json').write_text(json.dumps({'status':'blocked','blocker':'Failure C:/secret/file','native_folder':'C:/private','round':1}))
            progress=campaign_progress(root)
            self.assertNotIn('C:/',json.dumps(progress));self.assertIsNone(progress['totalTimeLimit'])
    def test_dead_worker_overrides_stale_running_state(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'status.json').write_text(json.dumps({'status':'running','pid':123,'active_candidate':'A-000087'}))
            with patch('lab_publish.worker_alive',return_value=False):
                p=campaign_progress(root)
            self.assertEqual(p['state'],'blocked');self.assertIn('no longer running',p['blocker'])
            self.assertEqual(p['activeCandidate'],'A-000087')
            with patch('lab_publish.worker_alive',return_value=True):self.assertEqual(campaign_progress(root)['state'],'running')
    def test_worker_check_does_not_accept_missing_pid(self):
        self.assertFalse(worker_alive(None))
        self.assertFalse(worker_alive(-1))
    def test_database_status_overrides_locked_or_stale_json(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'status.json').write_text('{"status":"running","pid":1}')
            db=sqlite3.connect(root/'campaign.sqlite3');db.execute('CREATE TABLE meta(name TEXT PRIMARY KEY,value TEXT)')
            db.execute('INSERT INTO meta VALUES (?,?)',('live_status',json.dumps({'status':'blocked','blocker':'durable status wins'})));db.commit();db.close()
            self.assertEqual(campaign_progress(root)['blocker'],'durable status wins')
    def test_live_estimate_cannot_claim_completed_feasibility(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);study=root/'attempts/A/1/verification';study.mkdir(parents=True)
            (study/'coupled.json').write_text(json.dumps({'mission':{'burned_block_fuel_kg':17000},'loading':{'required_kg':21000,'capacity_kg':22000,'capacity_screen_pass':True}}))
            db=sqlite3.connect(root/'campaign.sqlite3');db.execute('CREATE TABLE meta(name TEXT PRIMARY KEY,value TEXT)')
            db.execute('CREATE TABLE candidates(tag TEXT,status TEXT,attempt TEXT)');db.execute("INSERT INTO candidates VALUES('A-test','pending','attempts/A/1')")
            db.execute('INSERT INTO meta VALUES (?,?)',('live_status',json.dumps({'status':'running','pid':123,'active_candidate':'A-test'})));db.commit();db.close()
            with patch('lab_publish.worker_alive',return_value=True):p=campaign_progress(root)
            self.assertTrue(p['interim']['capacityScreenPass']);self.assertFalse(p['interim']['verified']);self.assertFalse(p['interim']['complete'])
            self.assertEqual(p['interim']['fuelKg'],17000)

class CompetitiveBenchmarkFeedTests(unittest.TestCase):
    def setUp(self):
        self.benchmark={'requirementVersion':'3.1.0','targetKg':14750}
        self.row={'requirementVersion':'3.1.0','fuelKg':14000,'fuelUpperKg':14500,
                  'verified':True,'benchmarkMet':True,'competitiveComparisonVerified':True}
    def test_old_acceptance_cannot_meet_new_benchmark(self):
        self.assertTrue(current_benchmark_met(self.row,self.benchmark))
        for version in ('3.0.0',None):
            self.assertFalse(current_benchmark_met({**self.row,'requirementVersion':version},self.benchmark))
    def test_low_fuel_without_comparison_is_not_a_win(self):
        self.assertFalse(current_benchmark_met({**self.row,'competitiveComparisonVerified':False},self.benchmark))
        for upper in (None,True,float('nan'),15000,13999):
            self.assertFalse(current_benchmark_met({**self.row,'fuelUpperKg':upper},self.benchmark))
        self.assertTrue(current_benchmark_met({**self.row,'fuelUpperKg':14750},self.benchmark))
    def test_benchmark_metadata_preserves_unmatched_reference_status(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'research';root.mkdir();package=Path(d)/'Pristine_Skies_Optimization'
            (package/'benchmarks').mkdir(parents=True)
            (package/'requirements.v3.json').write_text(json.dumps({'version':'3.1.0','requirements':[
                {'id':'block_fuel_target','criterion':{'maximum_kg':14750,'provisional':True}},
                {'id':'competitive_mission_comparison','criterion':{'improvement_fraction':.1}}]}))
            (package/'benchmarks/competitive.v1.json').write_text(json.dumps({'reference_fuel_kg':[
                {'id':'737_MAX_8','name':'737 MAX 8','fuel_kg':16408}],
                'reference_source':{'title':'ICAO reference','url':'https://icec.icao.int/reference.pdf'},
                'comparison_note':'Payload and reserves are unmatched.'}))
            value=benchmark_metadata(root)
            self.assertEqual(value['targetKg'],14750);self.assertEqual(value['matchedComparisonStatus'],'Unverified')
            self.assertEqual(value['references'][0]['fuelKg'],16408)
            self.assertIn('unmatched',value['comparisonNote'])

    def test_cached_positive_rechecks_external_sources_and_current_registry(self):
        # Reuse the explicitly synthetic gate fixture, never real aircraft data.
        module_path=str(Path(__file__).resolve().parents[2]/'Pristine_Skies_Optimization')
        original_path=list(sys.path)
        try:
            sys.path.insert(0,module_path)
            from test_competitive_benchmark import CompetitiveBenchmarkTests
            for mutation in ('changed_source','deleted_source','changed_registry','changed_archive'):
                with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as d:
                    fixture=CompetitiveBenchmarkTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
                    package=Path(d)/'optimization';folder=package/'continuous_runs/continuous_v6'
                    (folder/'records').mkdir(parents=True);(folder/'archives').mkdir()
                    registry=fixture.reg
                    (package/'requirements.v3.json').write_text(json.dumps(registry))
                    (folder/'plan.json').write_text(json.dumps({'registry':registry,'inputs':{'A':{'evidence_root':str(fixture.root)}}}))
                    candidate={'tag':'A-V6-000001','design':'A','round':1,'candidate_sha256':'candidate'}
                    study={'outcome':'study_completed','candidate_sha256':'candidate','coarse_polar_complete':True,
                           'sections':{'coupled':{'mission':{'burned_block_fuel_kg':14000}}},
                           'acceptance':{'evidence':fixture.evaluation['requirements']}}
                    archive=folder/'archives/candidate.zip'
                    with zipfile.ZipFile(archive,'w') as z:z.writestr('result.json',json.dumps({'candidate':candidate,'study':study}))
                    record={'candidate':candidate,'verdict':fixture.verdict(),'conditional_burned_block_fuel_kg':14000,
                            'archive_path':'archives/candidate.zip','archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
                    path=folder/'records/candidate.json';path.write_text(json.dumps(record))
                    with sqlite3.connect(folder/'campaign.sqlite3') as db:
                        db.execute('CREATE TABLE candidates(slot INTEGER,status TEXT,candidate_sha256 TEXT,record_path TEXT,record_sha256 TEXT,tag TEXT,design TEXT,archive_path TEXT,archive_sha256 TEXT)')
                        db.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?)',(0,'completed','candidate','records/candidate.json',
                            hashlib.sha256(path.read_bytes()).hexdigest(),candidate['tag'],'A',record['archive_path'],record['archive_sha256']))
                    db.close()
                    row=continuous_records(folder,registry['version'])[0]
                    self.assertTrue(current_benchmark_met(row,{'requirementVersion':registry['version'],'targetKg':14750}))
                    source=fixture.root/'synthetic_source.txt'
                    if mutation=='changed_source':source.write_text('ALTERED SYNTHETIC SOURCE')
                    elif mutation=='deleted_source':source.unlink()
                    elif mutation=='changed_archive':archive.write_bytes(b'corrupt')
                    else:
                        registry['requirements'][1]['criterion']['maximum_kg']=13000
                        (package/'requirements.v3.json').write_text(json.dumps(registry))
                    row=continuous_records(folder,registry['version'])[0]
                    self.assertFalse(row['benchmarkMet']);self.assertFalse(row['verified'])
                    self.assertFalse(current_benchmark_met(row,{'requirementVersion':registry['version'],'targetKg':14750}))
        finally:
            sys.path[:]=original_path

if __name__=='__main__':unittest.main()
