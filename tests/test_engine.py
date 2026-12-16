from engine import retrieve, analyze

def test_retrieval():
    assert retrieve('revenue')[0]['source']=='demo_report.txt'
    assert retrieve('zzzzzz')==[]

def test_analysis():
    assert analyze()['mae']>=0
