import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import derive_plot_values


class PlotInputTests(unittest.TestCase):
    def test_values_derive_from_query_records(self):
        values=derive_plot_values.derive(ROOT)
        self.assertEqual(len(values['thresholds']),16)
        self.assertEqual(len(values['optional_stack']),8)
        self.assertEqual(values['optional_stack'][0]['real_topic_hit'],25/28)

    def test_changed_reference_is_not_a_plot_input(self):
        original=derive_plot_values.read
        def altered(path):
            value=original(path)
            if path.name=='plot_payload.json':
                value=copy.deepcopy(value)
                value['optional_stack'][0]['paper_faithfulness']=1.0
            return value
        with patch.object(derive_plot_values,'read',altered),self.assertRaises(ValueError):
            derive_plot_values.derive(ROOT)

    def test_missing_topic_record_rejected(self):
        original=derive_plot_values.read
        def altered(path):
            value=original(path)
            if path.name=='topic_retrieval.json':
                value=copy.deepcopy(value)
                value['rows'].pop()
            return value
        with patch.object(derive_plot_values,'read',altered),self.assertRaises(ValueError):
            derive_plot_values.derive(ROOT)

    def test_duplicate_threshold_cell_rejected(self):
        original=derive_plot_values.read
        def altered(path):
            value=original(path)
            if path.name=='plot_payload.json':
                value=copy.deepcopy(value)
                value['thresholds'][-1]=value['thresholds'][-2]
            return value
        with patch.object(derive_plot_values,'read',altered),self.assertRaises(ValueError):
            derive_plot_values.derive(ROOT)


if __name__=='__main__':
    unittest.main()
