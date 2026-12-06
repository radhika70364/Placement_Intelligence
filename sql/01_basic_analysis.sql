-- =========================================
-- PLACEMENT INTELLIGENCE SYSTEM
-- Basic ANALYSIS
-- =========================================

-- Step 1: Create Database
CREATE DATABASE IF NOT EXISTS placement_intelligence;
USE placement_intelligence;

-- Step 2: Table 1 - students (Master Entity)
CREATE TABLE IF NOT EXISTS students (
    student_id INT PRIMARY KEY,
    gender VARCHAR(20),
    cgpa DECIMAL(3,2),
    backlogs INT,
    aptitude_score DECIMAL(5,2),
    communication_score DECIMAL(5,2)
);

-- Step 3: Table 2 - internships
CREATE TABLE IF NOT EXISTS internships (
    internship_id INT AUTO_INCREMENT PRIMARY KEY,
    student_id INT,
    company VARCHAR(100),
    duration_months INT,
    domain VARCHAR(50),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- Step 4: Table 3 - projects
CREATE TABLE IF NOT EXISTS projects (
    project_id INT AUTO_INCREMENT PRIMARY KEY,
    student_id INT,
    project_name VARCHAR(150),
    domain VARCHAR(50),
    technology VARCHAR(100),
    complexity VARCHAR(20), -- e.g., 'Basic', 'Intermediate', 'Advanced'
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- Step 5: Table 4 - student_skills (Composite Key)
CREATE TABLE IF NOT EXISTS student_skills (
    student_id INT,
    skill VARCHAR(50),
    proficiency VARCHAR(20), -- e.g., 'Basic', 'Intermediate', 'Advanced'
    PRIMARY KEY (student_id, skill),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- Step 6: Table 5 - placements
CREATE TABLE IF NOT EXISTS placements (
    student_id INT PRIMARY KEY,
    placement_status VARCHAR(20), -- e.g., 'Placed', 'Not Placed'
    company VARCHAR(100),
    role VARCHAR(100),
    salary DECIMAL(10,2),
    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
);

-- Step 7: Table 6 - role_requirements (Composite Key)
CREATE TABLE IF NOT EXISTS role_requirements (
    role VARCHAR(100),
    skill VARCHAR(50),
    importance DECIMAL(3,2), -- e.g., 0.95
    PRIMARY KEY (role, skill)
);

USE placement_intelligence;

-- Note: Schema setup is defined above. Keep data-reset statements out of
-- analysis scripts to prevent accidental modification of existing records.
-- Add certification_count if migrating an older schema:
-- ALTER TABLE students ADD COLUMN certification_count INT DEFAULT 0;

SELECT COUNT(*) AS student_count FROM students;
SELECT COUNT(*) AS internship_count FROM internships;
SELECT COUNT(*) AS project_count FROM projects;
SELECT COUNT(*) AS skill_count FROM student_skills;
SELECT COUNT(*) AS placement_count FROM placements;

SELECT *
FROM role_requirements
ORDER BY role, importance DESC;

SELECT *
FROM students
LIMIT 10;

SELECT *
FROM placements
LIMIT 10;

SELECT
    placement_status,
    COUNT(*) AS total_students
FROM placements
GROUP BY placement_status;

SELECT
    s.student_id,
    s.cgpa,
    s.certification_count,
    COUNT(DISTINCT i.internship_id) AS internships,
    COUNT(DISTINCT pr.project_id) AS projects,
    COUNT(DISTINCT ss.skill) AS skills,
    p.placement_status,
    p.role,
    p.salary
FROM students s
LEFT JOIN internships i
    ON s.student_id = i.student_id
LEFT JOIN projects pr
    ON s.student_id = pr.student_id
LEFT JOIN student_skills ss
    ON s.student_id = ss.student_id
LEFT JOIN placements p
    ON s.student_id = p.student_id
GROUP BY
    s.student_id,
    s.cgpa,
    s.certification_count,
    p.placement_status,
    p.role,
    p.salary
LIMIT 10;