from ultralytics import YOLO
import cv2
import winsound
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import time

# Faculty email details
sender_email = "2303031240571@paruluniversity.ac.in"
receiver_email = "kuchipudilakshmivenkatesh@gmail.com"
password = "psru sjdo cmib aqsj"  # Use App Password for Gmail

def send_email_notification():
    global last_sent_time
    current_time = time.time()
    
    # Prevent spamming
    if current_time - last_sent_time < cooldown:
        return
    
    msg = MIMEMultipart()
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg["Subject"] = "Phone Detected in Classroom"

    body = "Alert: A student is detected using a phone in your class."
    msg.attach(MIMEText(body, "plain"))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, password)
        server.sendmail(sender_email, receiver_email, msg.as_string())
        server.quit()
        print("Email sent successfully!")
        last_sent_time = current_time
    except Exception as e:
        print(f"Error sending email: {e}")


# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # small, fast model

cap = cv2.VideoCapture(0)

last_sent_time = 0
cooldown = 300  # 5 minutes

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run detection
    results = model(frame)
    
    phone_users = 0
    total_students = 0
    
    # Extract detections
    for box in results[0].boxes:
        cls = int(box.cls[0])  # class id
        label = model.names[cls]
        
        if label == "person":
            total_students += 1
            # Check overlap with phones
            person_box = box.xyxy[0].cpu().numpy()
            for phone_box in results[0].boxes:
                phone_cls = int(phone_box.cls[0])
                phone_label = model.names[phone_cls]
                if phone_label == "cell phone":
                    phone_xy = phone_box.xyxy[0].cpu().numpy()
                    
                    # Simple overlap check
                    if (phone_xy[0] > person_box[0] and phone_xy[2] < person_box[2] and
                        phone_xy[1] > person_box[1] and phone_xy[3] < person_box[3]):
                        phone_users += 1
                        break
    
    non_phone_users = total_students - phone_users
    
    # Display counts
    cv2.putText(frame, f"Phone Users: {phone_users}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
        
        
        
    cv2.putText(frame, f"Not Using Phone: {non_phone_users}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show annotated frame
    annotated_frame = results[0].plot()
    cv2.imshow("Classroom Monitor", annotated_frame)
    
    

    
    if phone_users>=1:
        send_email_notification()
        winsound.Beep(1200, 1000)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
