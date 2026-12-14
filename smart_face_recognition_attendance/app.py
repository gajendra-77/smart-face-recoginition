
import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

# Import database functions
from src.database import (
    initialize_database,
    save_person,
    get_all_people,
    add_attendance,
    get_attendance_records,
)

# Import face recognition functions
from src.face_engine import (
    create_face_embedding,
    find_matching_person,
)


# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Smart Face Recognition Attendance",
    page_icon="📷",
    layout="wide"
)


# ---------------------------------
# 2. INITIALIZE DATABASE
# ---------------------------------

initialize_database()


# ---------------------------------
# 3. APPLICATION TITLE
# ---------------------------------

st.title("📷 Smart Face Recognition Attendance System")

st.write(
    "An AI-powered attendance application "
    "using Deep Learning and Face Recognition."
)


# ---------------------------------
# 4. SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select an option",
    [
        "Register Person",
        "Mark Attendance",
        "Attendance Dashboard"
    ]
)


# ---------------------------------
# 5. IMAGE PROCESSING FUNCTION
# ---------------------------------

def read_uploaded_image(uploaded_file):

    image = Image.open(uploaded_file).convert("RGB")

    image_array = np.array(image)

    return image_array


# ---------------------------------
# 6. REGISTER PERSON
# ---------------------------------

if page == "Register Person":

    st.header("Register New Person")

    employee_id = st.text_input("Enter Employee ID")

    name = st.text_input("Enter Full Name")

    photo = st.camera_input("Capture Face Image")

    if photo is None:

        photo = st.file_uploader(
            "Or upload a face image",
            type=["jpg", "jpeg", "png"],
            key="register_upload"
        )

    if st.button("Register Person"):

        if not employee_id.strip() or not name.strip() or photo is None:

            st.error(
                "Please enter Employee ID, Name and Face Image."
            )

        else:

            registered_people = get_all_people()

            existing_ids = [
                person["employee_id"]
                for person in registered_people
            ]

            if employee_id.strip() in existing_ids:

                st.warning("Employee ID already exists.")

            else:

                try:

                    image_rgb = read_uploaded_image(photo)

                    embedding = create_face_embedding(image_rgb)

                    save_person(
                        employee_id.strip(),
                        name.strip(),
                        embedding
                    )

                    st.success(
                        f"{name} registered successfully!"
                    )

                except Exception as error:

                    st.error(
                        f"Registration failed: {error}"
                    )


# ---------------------------------
# 7. MARK ATTENDANCE
# ---------------------------------

elif page == "Mark Attendance":

    st.header("Face Recognition Attendance")

    photo = st.camera_input("Capture Face for Attendance")

    if photo is None:

        photo = st.file_uploader(
            "Or upload a face image",
            type=["jpg", "jpeg", "png"],
            key="attendance_upload"
        )

    if st.button("Recognize and Mark Attendance"):

        if photo is None:

            st.error("Please capture or upload a face image.")

        else:

            registered_people = get_all_people()

            if not registered_people:

                st.warning(
                    "No registered people found. Register first."
                )

            else:

                try:

                    image_rgb = read_uploaded_image(photo)

                    query_embedding = create_face_embedding(
                        image_rgb
                    )

                    person, distance = find_matching_person(
                        query_embedding,
                        registered_people,
                        threshold=0.30
                    )

                    if person is None:

                        st.error("Unknown Person!")

                        st.write(
                            f"Closest match distance: {distance:.4f}"
                        )

                    else:

                        marked = add_attendance(
                            person["employee_id"]
                        )

                        if marked:

                            st.success(
                                f"Attendance marked successfully for "
                                f"{person['name']}!"
                            )

                        else:

                            st.info(
                                f"Attendance already marked today for "
                                f"{person['name']}."
                            )

                        st.write(
                            f"Employee ID: {person['employee_id']}"
                        )

                        st.write(
                            f"Matching Distance: {distance:.4f}"
                        )

                except Exception as error:

                    st.error(
                        f"Recognition failed: {error}"
                    )


# ---------------------------------
# 8. ATTENDANCE DASHBOARD
# ---------------------------------

elif page == "Attendance Dashboard":

    st.header("Attendance Dashboard")

    records = get_attendance_records()

    if records:

        df = pd.DataFrame(records)

        st.subheader("Attendance Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Attendance Records",
                len(df)
            )

        with col2:

            st.metric(
                "Unique Employees Present",
                df["Employee ID"].nunique()
            )

        st.subheader("Attendance Records")

        st.dataframe(
            df,
            use_container_width=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Attendance Report",
            data=csv_data,
            file_name="attendance_report.csv",
            mime="text/csv"
        )

    else:

        st.info("No attendance records available yet.")


# ---------------------------------
# 9. FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Developed using Python, DeepFace, FaceNet512, "
    "OpenCV, SQLite and Streamlit."
)

st.caption(
    "Learning prototype only. Face matching is not proof of identity; "
    "liveness detection and production-grade biometric security "
    "are not implemented."
)
