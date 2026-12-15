"""No network, email, private training data or real secrets needed."""
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
import pandas as pd
import operations

ROOT = Path(__file__).parent


class Operations(TestCase):
    def test_benchmark(self):
        rows = json.loads((ROOT/'benchmark.json').read_text())
        self.assertEqual(len(rows),15)
        for size in (1000,5000,10000):
            group = [r for r in rows if r['labels']==size]
            self.assertEqual({r['fold'] for r in group},set(range(5)))
            self.assertEqual(sum(r['test_users'] for r in group),1845851)
            self.assertEqual(sum(r['advertisers'] for r in group),469)
            for row in group:
                m = row['metrics']
                self.assertAlmostEqual(m['Grouped']['loss'],m['Logistic']['loss'],places=5)

    @patch.dict(os.environ,SMTP_HOST='example.invalid',SMTP_FROM='a@example.invalid',
                ALERT_TO='b@example.invalid',SMTP_USER='test',SMTP_PASSWORD='test')
    @patch('operations.smtplib.SMTP_SSL')
    def test_alert(self, smtp):
        report = dict(write_errors=0,methods={'Weighted':{'status':'insufficient_data'}})
        self.assertFalse(operations.notify(report))
        smtp.assert_not_called()
        report['methods']['Weighted']['status']='alert'
        self.assertTrue(operations.notify(report))
        smtp.return_value.__enter__.return_value.send_message.assert_called_once()

    def test_candidate(self):
        codes = json.loads((ROOT/'transfer.json').read_text())['codes']
        frame = pd.DataFrame([(s,i,c,100,1+i) for s in ('train','validation')
                              for i in range(4) for c in codes],
                             columns=['split','recency_bin','context_code','total','positive'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'counts.csv'
            frame.to_csv(path,index=False)
            result = operations.candidate(path)
            self.assertEqual(result['promotion'],'manual review')
            self.assertEqual(len(result['coefficients']),17)
            frame.iloc[1:].to_csv(path,index=False)
            with self.assertRaises(ValueError):
                operations.candidate(path)
