"""Check schedule generation and the statistical analysis procedure."""
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats


class ProcedureTests(unittest.TestCase):
    def test_holm_is_applied_over_the_days_of_each_hypothesis(self):
        with tempfile.TemporaryDirectory(prefix='rtm_holm_') as folder:
            with patch.dict(os.environ,{'RTM_EXPERIMENT_DIR':folder}):
                from sensitivity_tools import analyse
            def row(label,family,p):
                return dict(hypothesis=label,family=family,p_value=p,mean=-1.,ci_low=-2.,ci_high=0.,
                            expected_direction='decrease',test_status='paired_t_normal_approximation')
            rows=[row('H1','H1',p) for p in (.01,.02,.04)]+[row('H5a','H5',.01),row('H5a','H5',.3),
                                                           row('H5b','H5',.012),row('H5b','H5',.02)]
            analyse.decide(rows,.05)
            self.assertAlmostEqual(rows[0]['p_holm'],.03)
            self.assertEqual([r['conclusion'] for r in rows[:3]],['Supported']*3)
            self.assertAlmostEqual(rows[3]['p_holm'],.04)
            self.assertEqual(rows[4]['conclusion'],'Not established')

    def test_range_ranking_pairs_ends_with_reference_and_fits_slope(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(prefix='rtm_rank_') as folder:
            with patch.dict(os.environ,{'RTM_EXPERIMENT_DIR':folder}):
                from sensitivity_tools import analyse
            seeds=[1,2,3,4]
            sweeps=[dict(case=f'x_{v}',factor='x',mode='mobile',value=v,reference=2,unit='u',baseline_case='ref')
                    for v in (1,2,3)]
            rows=[dict(case='ref',seed=s,all_delay_regular=10+s,all_large_delay=0.,electric_energy_extension=1.,
                       hydrogen_turnaround=5.,all_cancelled=0.) for s in seeds]
            rows+=[dict(case=f'x_{v}',seed=s,all_delay_regular=10+s+4*(v-2),all_large_delay=0.,electric_energy_extension=1.,
                        hydrogen_turnaround=5.,all_cancelled=0.)
                   for v in (1,2,3) for s in seeds]
            table=analyse.oat_ranking(pd.DataFrame(rows),dict(sweeps=sweeps),seeds)
            delay=table[table.metric=='all_delay_regular'].iloc[0]
            self.assertEqual((delay.low_value,delay.high_value),(1,3))
            self.assertAlmostEqual(delay.low_change,-4)
            self.assertAlmostEqual(delay.high_change,4)
            self.assertAlmostEqual(delay.swing,8)
            self.assertAlmostEqual(delay.slope,4)
            flat=table[table.metric=='electric_energy_extension'].iloc[0]
            self.assertEqual((flat.swing,flat.slope,flat.r_squared),(0,0,0))

    def test_cv_stabilisation_reports_first_stable_run(self):
        import pandas as pd
        from sensitivity_tools.precision import cv_stabilisation
        history=pd.DataFrame(dict(target='arm:a:all_delay',metric='all_delay',n=range(1,7),
                                  cv=[.5,.4,.3,.3001,.3002,.3001]))
        result=cv_stabilisation(history).iloc[0]
        self.assertEqual(result.stable_from_n,4)
        self.assertAlmostEqual(result.final_cv,.3001)

    def test_slide_41_test_choice_effect_size_and_partial_p(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(prefix='rtm_slide41_') as folder:
            with patch.dict(os.environ,{'RTM_EXPERIMENT_DIR':folder}):
                from sensitivity_tools import analyse
            rng=np.random.default_rng(7)
            seeds=list(range(60))
            normal=stats.norm.ppf((np.arange(60)+.5)/60)
            skewed=rng.exponential(1.,60)**3
            frame=pd.DataFrame(
                [dict(case='a',seed=s,m=10+normal[s],k=skewed[s]) for s in seeds]+
                [dict(case='b',seed=s,m=10.,k=0.) for s in seeds])
            first=analyse.paired_result(('T','a','b','m',1),frame,seeds,np.random.default_rng(1))
            self.assertTrue(first['difference_normal'])
            self.assertEqual(first['test'],'paired t-test')
            self.assertEqual(first['p_value'],first['p_two_sided'])
            second=analyse.paired_result(('W','a','b','k',1),frame,seeds,np.random.default_rng(1))
            self.assertGreater(second['difference_excess_kurtosis'],2)
            self.assertEqual(second['test'],'Wilcoxon signed-rank')
            self.assertEqual(second['p_value'],second['wilcoxon_two_sided_p'])
            self.assertAlmostEqual(first['cohen_dz'],normal.mean()/normal.std(ddof=1))
            self.assertLess(first['cohen_dz_ci_low'],first['cohen_dz'])
            self.assertAlmostEqual(analyse.hodges_lehmann([1.,2.,10.]),np.median([1,1.5,5.5,2,6,10]))
            self.assertEqual([analyse.magnitude(d) for d in (.1,.3,.6,.9,-.9)],
                             ['negligible','small','medium','large','large'])
            x,y=rng.normal(size=40),rng.normal(size=40)
            r=stats.pearsonr(x,y)
            self.assertAlmostEqual(analyse.partial_p(r.statistic,40,0),r.pvalue)
            self.assertEqual(analyse.distribution([1.,2.,3.,4.,5.])['median'],3.)


if __name__=='__main__':
    unittest.main()
