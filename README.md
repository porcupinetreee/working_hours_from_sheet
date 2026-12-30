# working_hours_from_sheet


This script is created to detect handwritten numbers from a timesheet.

Dataset is created from QMNIST. QMNIST contains of numbers from 0 to 9 but my timesheet has floating numbers. To overcome this problem, I created new arbitrary dataset using indivudial numbers from QMNIST dataset.

A CRNN model is trained using this dataset and following results are achieved:

We pick 4 points which define following rectangle marked with red.
<img width="1321" height="949" alt="image" src="https://github.com/user-attachments/assets/60346f9c-548b-4d8d-809b-772e302e70ba" />

After that, we filter out empty boxes and take pictures from numbers only. These boxes are minimized to size of pytorch object (1,1,28,96) and fed into model, you can see detected numbers like following ( x -> # , where x is box number and # is the number detected. ):

<img width="1267" height="496" alt="image" src="https://github.com/user-attachments/assets/0f4c6acc-bc4a-4f4f-8d3d-95d13cd6b2ca" />

above picture, we dont consider time type, we check only floating numbers. We have high accuracy overall. 


