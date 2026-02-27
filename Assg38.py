import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



#Encoded label info:
# 1 -> Pass
# 0 -> Fail
def main():
    border="-"*50
    df=pd.read_csv("student_performance_ml.csv")
    print("first 5 records of the student data set is: ")
    print(df.head())
    print("Last 5 records of student data set is: ")
    print(df.tail())
    print(border)
    print(border)
    print(f"Number of rows in student data set are {df.shape[0]}")
    print(f"Number of columns in student data set are {df.shape[1]}")
    print(border)
    print(f"The Column headers in this student data set are : {list(df.columns.values)}")
    columnHeaderList=list(df.columns.values)
    dic={}
    for i in range(0,len(columnHeaderList)):
        type1=type(df[columnHeaderList[i]])
        dic[columnHeaderList[i]]=type1
    print(border)
    print("Below is the information of the data type of the series in the student data frame")
    print(dic)
    print(border)
    print(df.dtypes)

    #Total number of students
    print(border)
    print("Number of total studens are: ",df.shape[0])
    print(border)
    #Number of passed and failed students
    fresultList=list(df["FinalResult"])
    print(fresultList)
    passed=0
    fail=0
    for i in range(0,len(fresultList)):
        if fresultList[i]==1:
            passed+=1
        else:
            fail+=1
    print(border)
    print(f"Number of passed students are: {passed}")
    print(f"Number of failed students are: {fail}")
    print(border)    

    # Plot countplot to see how many of them have passed
    g=sns.countplot(x="FinalResult",data=df)
    plt.title("Number of students passed and failed")
    plt.show()
    #Describe function for data
    print(df.describe)
    print(border)
    #Average of stude hours
    studyhourlist=list(df["StudyHours"])
    sum=0
    for i in range(0,len(studyhourlist)):
        sum=sum+studyhourlist[i]
    avg=sum/30
    print("Average study hours in student dataset is: ",avg)

    avg_attendance=df["Attendance"].mean()
    print("Average attendance is: ",avg_attendance)
    max_prev=df["PreviousScore"].max()
    print("Maximum previos score is: ",max_prev)
    min_sleep=df["SleepHours"].min()
    print("Minimum sleep hours are: ",min_sleep)

    ################################################################
    #Understanding the distribution of final results
    ################################################################
    print(border)
    print(border)
    dist=df["FinalResult"].value_counts()
    print(dist)
    passedPer=18/30*100
    failedPer=12/30*100
    print("Passed student percentage: ",passedPer)
    print("Failed student percentage: ",failedPer)
    
    ################################################################
    #Is the distribution of dataset equal?
    ################################################################
    ###Ans-> So percentage of passed students is more than 20 percent of failed ones, so
    ## data set is not equally distributed and has mild imbalance, in ML we call dataset is heavily 
    # imbalanced when the class distribution is 90-10 or 95-10 or 99-1


    ################################################################
    #analyse whether study hours increase the rate of passing?
    #attendance rates increases the chance of passing?
    ################################################################

    sns.boxplot(data=df,x=df["FinalResult"],y=df["StudyHours"])
    plt.show()

     ################################################################
    #Does higher attendance increase findal result
    ################################################################
    #I am plotting box and whiskher plot

    sns.boxplot(data=df,x=df["FinalResult"],y=df["Attendance"])
    plt.show()
    


    ################################################################
    #Plot a histogram of study hours
    ################################################################
    sns.histplot(x=df["StudyHours"])
    plt.show()

    ################################################################
    #Plot a scatter plot between study hours and previous score
    ################################################################

    sns.scatterplot(x=df["PreviousScore"],y=df["StudyHours"])
    plt.show()

    #Draw a boxplot for attendance, see wher

    ################################################################
    #Draw a boxplot for attendance, see whether there are any outliers present
    ################################################################

    sns.boxplot(x=df["FinalResult"],y=df["Attendance"],color="red")
    plt.show()

    ################################################################
    #Look at the relationship between assingments completed and final result
    #iam plotting a boxplot to understand this
    ################################################################
    sns.boxplot(x=df["FinalResult"],y=df["AssignmentsCompleted"],color="black")
    plt.show()

    ################################################################
    #Plot sleep hours against final result. Does sleeping more give you success 
    ################################################################
    sns.boxplot(x=df["FinalResult"],y=df["SleepHours"],color="orange")
    plt.show() 


if __name__=="__main__":
    main()