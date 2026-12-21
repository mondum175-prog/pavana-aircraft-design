import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
from ps.core import ROOT,identity,read,legacy,save
from ps.geometry import FAMILIES,parameters,layout,pilot_variables,schema,model_script
from ps.evaluation import Budget,BudgetExhausted,atmosphere,intensity,payload
from ps.experiments import lhs,sensitivity,targeted,split_for
from ps.environments import TrainingBlocked,eligible,DesignEnv,SchedulingEnv
from ps.learning import design_fixture,scheduling_fixture,rollout,train_policy

class PipelineTests(unittest.TestCase):
    def test_mission_units_and_accounting(self):
        m=read(ROOT/'configs/mission.json')
        self.assertEqual(m['range_m']/1852,3000)
        self.assertAlmostEqual(m['altitude_m']/.3048,35000)
        self.assertEqual(payload(m),18000)
        self.assertAlmostEqual(intensity(18000,m),18000/(18*5556))
        self.assertIsNone(m['declared_mlw_kg'])

    def test_isa(self):
        self.assertAlmostEqual(atmosphere(0,.78)['density_kg_m3'],1.225,places=3)
        air=atmosphere(10668,.78)
        self.assertTrue(230<air['speed_m_s']<232)
        with self.assertRaises(ValueError):atmosphere(12000,.78)

    def test_parameter_area_closure(self):
        for f in list(FAMILIES)[:5]:
            p=parameters(f)
            g=layout(f,p)
            wings=g['wings'][:2] if f.endswith(('02','03')) else g['wings'][:1]
            area=sum(sum((b-a)*(c+d) for a,b,c,d in zip(w['y'],w['y'][1:],w['chord'],w['chord'][1:])) for w in wings)
            self.assertAlmostEqual(area,p['area_m2'])
            self.assertAlmostEqual(g['aspect_ratio'],p['span_m']**2/area)
            self.assertAlmostEqual((g['cg_reference_x_m']-g['mac_le_x_m'])/g['MAC_m'],p['cg_fraction_mac'])

    def test_bad_parameters(self):
        for p in ({'span_m':float('nan')},{'span_m':43},{'payload_kg':0},{'span_m':True}):
            with self.assertRaises(ValueError):parameters('PS-RL-B00',p)

    def test_geometry_export_order(self):
        with tempfile.TemporaryDirectory() as folder:
            p=parameters('PS-RL-B05')
            code=model_script('PS-RL-B05',p,layout('PS-RL-B05',p),Path(folder))
            self.assertLess(code.index('ComputeCompGeom'),code.index('ExportFile'))
            self.assertLess(code.index('DeleteGeom(mesh)'),code.index('ExportFile'))

    def test_lhs_seed_and_strata(self):
        f='PS-RL-B01'
        a=lhs(f,32,3187)
        self.assertEqual(a,lhs(f,32,3187))
        self.assertNotEqual(a,lhs(f,32,3188))
        for name in pilot_variables(f):
            lo,hi,_=schema(f)[name]
            slots=sorted(int((row[name]-lo)/(hi-lo)*32) for row in a)
            self.assertEqual(slots,list(range(32)))

    def test_sensitivities_one_variable(self):
        for family in FAMILIES:
            rows=list(sensitivity(family))
            self.assertEqual(len(rows),30)
            for name,p in rows:self.assertEqual(list(p),[name])

    def test_unverified_targeted_parent(self):
        with self.assertRaises(ValueError):list(targeted('PS-RL-B00',{'verified_feasible':False}))

    def test_family_splits(self):
        self.assertEqual(split_for('PS-RL-B04'),'validation')
        self.assertEqual(split_for('PS-RL-B05'),'test')

    def test_cache_identity(self):
        a={'mission':{'range':5556000},'solver':'v1','mesh':[7,17]}
        b=copy.deepcopy(a)
        b['mesh']=[13,33]
        self.assertNotEqual(identity(a),identity(b))
        b=copy.deepcopy(a)
        b['mission']['range']=5000000
        self.assertNotEqual(identity(a),identity(b))
        with self.assertRaises(ValueError):identity({'bad':float('nan')})

    def test_budget(self):
        with self.assertRaises(BudgetExhausted):Budget(10,0).take()
        for s,c in [(0,1),(float('nan'),1),(10,-1),(10,1.2)]:
            with self.assertRaises(ValueError):Budget(s,c)

    def test_design_step_and_reproducibility(self):
        e=design_fixture()
        state,_=e.reset(seed=11)
        self.assertTrue(np.all(np.isfinite(state)))
        _,r,done,_,_=e.step([0,0])
        self.assertEqual(r,0)
        self.assertFalse(done)
        a,ha=train_policy(design_fixture(),3,11)
        b,hb=train_policy(design_fixture(),3,11)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(ha,hb)

    def test_reward_exploits(self):
        for field in ('payload_kg','range_m'):
            env=design_fixture()
            real=env.evaluate
            def bad(f,p,m):
                m[field]/=2
                return real(f,p,m)
            env.evaluate=bad
            env.reset()
            _,reward,done,_,info=env.step([0,0])
            self.assertTrue(done)
            self.assertEqual(reward,-1000)
            self.assertFalse(info['valid'])

    def test_false_feasibility_does_not_authorize_aircraft_training(self):
        env=design_fixture()
        fake=dict(env.baseline,fixture=False)
        self.assertFalse(eligible(fake,env.mission))
        with self.assertRaises(TrainingBlocked):DesignEnv(env.family,env.bounds,fake,env.mission,env.evaluate)
        with self.assertRaises(TrainingBlocked):SchedulingEnv({'validated':True},None,1.)

    def test_design_solver_failure(self):
        env=design_fixture()
        env.evaluate=lambda *args:{'verified_feasible':False,'burned_block_kg':None}
        env.reset()
        obs,reward,done,_,_=env.step([0,0])
        self.assertEqual(reward,-1000)
        self.assertTrue(done)
        self.assertTrue(np.all(np.isfinite(obs)))

    def test_schedule_conservation_delay_capacity_and_cg(self):
        env=scheduling_fixture()
        _,initial=env.reset()
        start=sum(initial['tank_kg'])
        cg0=initial['cg_x_m']
        for step in range(8):
            _,_,done,_,info=env.step([1.])
            self.assertAlmostEqual(sum(info['tank_kg'])+info['burned_kg'],start,places=8)
            self.assertTrue(np.all(env.fuel<=env.capacity))
            self.assertTrue(np.all(env.fuel>=env.unusable))
            self.assertLessEqual(abs(info['transfer_rate_kg_s']),env.c['pump_rate_kg_s'])
            if step in (0,4):self.assertEqual(info['transfer_kg'],0.)
        self.assertTrue(done)
        self.assertNotEqual(info['cg_x_m'],cg0)
        expected=((env.c['empty_and_payload_kg']+env.c['pump_mass_kg'])*env.c['dry_cg_x_m']+env.fuel@env.tank_x)/info['mass_kg']
        self.assertAlmostEqual(info['cg_x_m'],expected)
        self.assertAlmostEqual(info['trim_deg'],3*(19.95-info['cg_x_m']))

    def test_post_burn_limit_failure(self):
        env=scheduling_fixture()
        env.flight_model=lambda state:{'valid':sum(state['tank_kg'])>9500,'fuel_kg_s':1.,'trim_deg':0.,'static_margin':.1}
        env.reset()
        _,reward,done,_,info=env.step([0])
        self.assertTrue(done)
        self.assertEqual(reward,-1000)
        self.assertAlmostEqual(info['burned_kg'],480)

    def test_reserve_enforced(self):
        env=scheduling_fixture()
        env.c['reserve_kg']=9000
        reward,trace=rollout(env,lambda obs:[0],1)
        self.assertEqual(reward,-1000)

    def test_box_envelope(self):
        legacy()
        from box_sections import section
        upper=[(0,0),(.2,.06),(.8,.06),(1,0)]
        lower=[(x,-z) for x,z in upper]
        fit=section(upper,lower,5.,.01)
        self.assertGreaterEqual(fit['minimum_clearance_m'],.01-1e-8)
        polygon=fit['polygon_local_m']
        self.assertLess(max(z for x,z in polygon)-min(z for x,z in polygon),.6)

    def test_trim_residuals_failure_and_limits(self):
        legacy()
        from campaign import trim
        def response(a,d):
            return {'history_accepted':True,'cl':.1*a+.04*d,'cmy':.01*a-.03*d,'alpha_deg':a,'incidence_deg':d}
        out=trim(response,.35,0,0,8)
        self.assertTrue(out['accepted'])
        self.assertLess(abs(out['point']['cl']-.35),.001)
        self.assertLess(abs(out['point']['cmy']),.001)
        self.assertFalse(trim(lambda *args:{'history_accepted':False},.35,0,0)['accepted'])
        self.assertFalse(trim(response,2.,0,0,12)['accepted'])

    def test_fuel_mission_no_failed_polar(self):
        legacy()
        from mission import validate_polar
        with self.assertRaises(ValueError):validate_polar({'contiguous':True,'points':[{'cl':.2,'cd_total':.02,'accepted':False}]})

if __name__=='__main__':unittest.main()
