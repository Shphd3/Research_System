from word_features import classify,words

def test_boundaries():
    table={'Ġte':0,'le':1,'scope':2,'Ġlab':3,'-':4,'Ġthe':5,'.':6,'1':7,'ĠBa':8,'Ġâ':9,"'":10}
    x=[3,0,1,2,5,6,0,7,3,4,3,10,8,9,0,2]
    assert list(words(x,classify(table)))==[(1,4,'telescope'),(4,5,'the'),(12,13,'Ba')]

