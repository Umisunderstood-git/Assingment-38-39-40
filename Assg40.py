#Clean code
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def loadDataset(datasetname):
    df=pd.read_csv(datasetname)
    return df

def train_test_splitx(Data):
    df=pd.DataFrame(Data)
    dataheader=df.columns.values
    numberofColumns=len(dataheader)

    X=df.drop(dataheader[numberofColumns-1],axis=1)
    Y=df[dataheader[numberofColumns-1]]
    print(X)
    print("*"*50)
    print(Y)
    print("*"*50)
    XTrain,XTest,YTrain,YTest=train_test_split(X,Y,test_size=0.2,random_state=42)
    return XTrain,XTest,YTrain,YTest

def decisiontreeMaxDepth1(XTrain,YTrain):
    model1=DecisionTreeClassifier(max_depth=1)
    trainedModel=model1.fit(XTrain,YTrain)
    return trainedModel

def decisiontreeMaxDepth3(XTrain,YTrain):
    model1=DecisionTreeClassifier(max_depth=3)
    trainedModel=model1.fit(XTrain,YTrain)
    return trainedModel

def getAccuracy(testresults,YTest):
    accuracy=accuracy_score(testresults,YTest)
    return accuracy

def getHistogram(data,X):
    sns.histplot(x=data[X])
    plt.show()

def getBoxPlot(data,X,Y):
    sns.boxplot(x=data[X],y=data[Y])
    plt.show()

def getScatterPlot(data,X,Y):
    sns.scatterplot(x=data[X],y=data[Y])
    plt.show()


def main():

    datasetname=sys.argv[1]
    data=loadDataset(datasetname)
    XTrain,XTest,YTrain,YTest=train_test_splitx(data)
    modeldep1=decisiontreeMaxDepth1(XTrain,YTrain)
    modeldep3=decisiontreeMaxDepth3(XTrain,YTrain)


    #Testing the model in the main function itself 
    #Model with max depth=1
    test_resultsdep1=modeldep1.predict(XTest)
    accuracydep1=getAccuracy(test_resultsdep1,YTest)*100
    print("Accuracy of model with max depth 1 is : ",accuracydep1)
    
    test_resultsdep3=modeldep3.predict(XTest)
    accuracydep3=getAccuracy(test_resultsdep3,YTest)*100
    print("Accuracy of model with depth 3 is: ",accuracydep3)

    dataxx={
        "StudyHours":[6],
        "Attendance":[85],
        "PreviousScore":[66],
        "AssignmentsCompleted":[7],
        "SleepHours":[7]}# my estimate is that this student will pass
    dfdataxx=pd.DataFrame(dataxx)
    print("The data set we will be testing the model for: ")
    print(dfdataxx)
    dataxxResults=modeldep1.predict(dfdataxx)
    if dataxxResults==1:
        print("Student passed")
    else:
        print("Student failed")


    #Calling Data visualization functions
    getBoxPlot(data,"FinalResult","StudyHours")
    print("Here is your box plot\nclose the visualization for program to continue running")
    getHistogram(data,"StudyHours")

if __name__=="__main__":
    main()