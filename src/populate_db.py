import os
import random
import math
import mysql.connector

random.seed(42)


def get_db_config():
    password = os.getenv("MYSQL_PASSWORD")
    if not password:
        raise ValueError(
            "MYSQL_PASSWORD environment variable is not set. "
            "Configure it in .env or your shell before running populate_db.py."
        )
    return {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": password,
        "database": os.getenv("MYSQL_DATABASE", "placement_intelligence"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
    }

ROLE_REQUIREMENTS = {
    "Data Analyst": {
        "SQL": 0.95,
        "Excel": 0.85,
        "Power BI": 0.80,
        "Python": 0.75
    },
    "Software Engineer": {
        "Python": 0.90,
        "Java": 0.85,
        "Data Structures": 0.95,
        "Git": 0.75
    },
    "Data Scientist": {
        "Python": 0.95,
        "Machine Learning": 0.90,
        "SQL": 0.85,
        "Statistics": 0.90
    },
    "Web Developer": {
        "JavaScript": 0.90,
        "HTML/CSS": 0.85,
        "React": 0.80,
        "SQL": 0.65
    }
}

SKILLS = [
    "Python",
    "SQL",
    "Excel",
    "Power BI",
    "Java",
    "Data Structures",
    "Git",
    "Machine Learning",
    "Statistics",
    "JavaScript",
    "HTML/CSS",
    "React"
]

DOMAINS = [
    "FinTech",
    "EdTech",
    "HealthTech",
    "E-commerce",
    "Cybersecurity",
    "AI/ML"
]

COMPANIES = [
    "TCS",
    "Infosys",
    "Wipro",
    "Accenture",
    "Amazon",
    "Microsoft",
    "Deloitte"
]

PROFICIENCY_LEVELS = [
    "Basic",
    "Intermediate",
    "Advanced"
]

ROLE_SALARY_RANGES = {
    "Data Analyst": (450000, 950000),
    "Software Engineer": (500000, 1100000),
    "Data Scientist": (600000, 1200000),
    "Web Developer": (400000, 850000)
}


def get_db_connection():
    return mysql.connector.connect(**get_db_config())


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def choose_role(student_skills):
    role_scores = {}

    for role, requirements in ROLE_REQUIREMENTS.items():
        score = 0

        for skill, importance in requirements.items():
            if skill in student_skills:
                score += importance

        role_scores[role] = score + random.uniform(0, 1.5)

    return max(role_scores, key=role_scores.get)


def generate_salary(role):
    minimum, maximum = ROLE_SALARY_RANGES[role]
    return round(random.uniform(minimum, maximum), 2)


def generate_placement_probability(
    cgpa,
    backlogs,
    aptitude,
    communication,
    internship_count,
    project_count,
    certification_count,
    skill_count
):
    cgpa_score = (cgpa - 6.0) / 3.8
    aptitude_score = (aptitude - 45) / 53
    communication_score = (communication - 45) / 53

    internship_score = min(internship_count / 2, 1)
    project_score = min(project_count / 5, 1)
    certification_score = min(certification_count / 8, 1)
    skill_score = min(skill_count / 10, 1)

    backlog_penalty = min(backlogs / 3, 1)

    score = (
        2.2 * cgpa_score
        + 1.4 * aptitude_score
        + 1.2 * communication_score
        + 1.0 * internship_score
        + 0.8 * project_score
        + 0.5 * certification_score
        + 0.8 * skill_score
        - 1.8 * backlog_penalty
        - 2.5
    )

    score += random.gauss(0, 0.8)

    return sigmoid(score)


def clear_generated_data(cursor):
    cursor.execute("DELETE FROM placements")
    cursor.execute("DELETE FROM student_skills")
    cursor.execute("DELETE FROM projects")
    cursor.execute("DELETE FROM internships")
    cursor.execute("DELETE FROM students")


def insert_role_requirements(cursor):
    for role, requirements in ROLE_REQUIREMENTS.items():
        for skill, importance in requirements.items():
            cursor.execute(
                """
                INSERT INTO role_requirements (role, skill, importance)
                VALUES (%s, %s, %s)
                ON DUPLICATE KEY UPDATE importance = VALUES(importance)
                """,
                (role, skill, importance)
            )


def populate_database(num_students=2000):
    connection = get_db_connection()
    cursor = connection.cursor()

    try:
        clear_generated_data(cursor)
        insert_role_requirements(cursor)

        for student_id in range(1001, 1001 + num_students):

            gender = random.choice(["Male", "Female"])

            cgpa = round(
                max(
                    6.0,
                    min(
                        9.8,
                        random.gauss(7.7, 0.75)
                    )
                ),
                2
            )

            backlogs = random.choices(
                [0, 1, 2, 3],
                weights=[75, 17, 6, 2]
            )[0]

            aptitude_score = round(
                max(
                    45,
                    min(
                        98,
                        random.gauss(74, 12)
                    )
                ),
                2
            )

            communication_score = round(
                max(
                    45,
                    min(
                        98,
                        random.gauss(76, 11)
                    )
                ),
                2
            )

            certification_count = random.choices(
                range(0, 9),
                weights=[8, 15, 18, 18, 15, 11, 7, 5, 3]
            )[0]

            cursor.execute(
                """
                INSERT INTO students
                (
                    student_id,
                    gender,
                    cgpa,
                    backlogs,
                    aptitude_score,
                    communication_score,
                    certification_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    student_id,
                    gender,
                    cgpa,
                    backlogs,
                    aptitude_score,
                    communication_score,
                    certification_count
                )
            )

            internship_count = random.choices(
                [0, 1, 2],
                weights=[25, 60, 15]
            )[0]

            for _ in range(internship_count):
                company = random.choice(COMPANIES)
                duration = random.choice([1, 2, 3, 4, 6])
                domain = random.choice(DOMAINS)

                cursor.execute(
                    """
                    INSERT INTO internships
                    (
                        student_id,
                        company,
                        duration_months,
                        domain
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        student_id,
                        company,
                        duration,
                        domain
                    )
                )

            project_count = random.choices(
                [1, 2, 3, 4, 5],
                weights=[15, 30, 30, 17, 8]
            )[0]

            for project_number in range(1, project_count + 1):

                project_domain = random.choice(DOMAINS)
                project_technology = random.choice(SKILLS)
                complexity = random.choices(
                    ["Basic", "Intermediate", "Advanced"],
                    weights=[25, 55, 20]
                )[0]

                project_name = (
                    f"{project_domain} "
                    f"{project_technology} Project "
                    f"{project_number}"
                )

                cursor.execute(
                    """
                    INSERT INTO projects
                    (
                        student_id,
                        project_name,
                        domain,
                        technology,
                        complexity
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        student_id,
                        project_name,
                        project_domain,
                        project_technology,
                        complexity
                    )
                )

            skill_count = random.randint(3, 10)
            student_skills = random.sample(SKILLS, skill_count)

            for skill in student_skills:

                proficiency = random.choices(
                    PROFICIENCY_LEVELS,
                    weights=[30, 50, 20]
                )[0]

                cursor.execute(
                    """
                    INSERT INTO student_skills
                    (
                        student_id,
                        skill,
                        proficiency
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (
                        student_id,
                        skill,
                        proficiency
                    )
                )

            placement_probability = generate_placement_probability(
                cgpa,
                backlogs,
                aptitude_score,
                communication_score,
                internship_count,
                project_count,
                certification_count,
                skill_count
            )

            is_placed = random.random() < placement_probability

            if is_placed:

                role = choose_role(student_skills)
                company = random.choice(COMPANIES)
                salary = generate_salary(role)

                placement_status = "Placed"

            else:

                role = None
                company = None
                salary = None

                placement_status = "Not Placed"

            cursor.execute(
                """
                INSERT INTO placements
                (
                    student_id,
                    placement_status,
                    company,
                    role,
                    salary
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    student_id,
                    placement_status,
                    company,
                    role,
                    salary
                )
            )

        connection.commit()

        print(f"Successfully generated {num_students} students.")

    except Exception as e:
        connection.rollback()
        print("Error:", e)

    finally:
        cursor.close()
        connection.close()


if __name__ == "__main__":
    populate_database(2000)