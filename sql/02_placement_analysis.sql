-- =========================================
-- PLACEMENT INTELLIGENCE SYSTEM
-- Placement ANALYSIS
-- =========================================

USE placement_intelligence;

-- overall placement rate
SELECT
    placement_status,
    COUNT(*) AS students,
    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM placements),
        2
    ) AS percentage
FROM placements
GROUP BY placement_status;

-- Average CGPA by placement status
SELECT
    p.placement_status,
    COUNT(*) AS students,
    ROUND(AVG(s.cgpa), 2) AS average_cgpa
FROM students s
JOIN placements p
    ON s.student_id = p.student_id
GROUP BY p.placement_status;

-- Placement rate by CGPA category
SELECT
    CASE
        WHEN s.cgpa < 7.0 THEN 'Below 7'
        WHEN s.cgpa < 8.0 THEN '7.0 - 7.99'
        WHEN s.cgpa < 9.0 THEN '8.0 - 8.99'
        ELSE '9.0+'
    END AS cgpa_range,
    COUNT(*) AS total_students,
    SUM(
        CASE
            WHEN p.placement_status = 'Placed' THEN 1
            ELSE 0
        END
    ) AS placed_students,
    ROUND(
        SUM(
            CASE
                WHEN p.placement_status = 'Placed' THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS placement_rate
FROM students s
JOIN placements p
    ON s.student_id = p.student_id
GROUP BY
    CASE
        WHEN s.cgpa < 7.0 THEN 'Below 7'
        WHEN s.cgpa < 8.0 THEN '7.0 - 7.99'
        WHEN s.cgpa < 9.0 THEN '8.0 - 8.99'
        ELSE '9.0+'
    END
ORDER BY cgpa_range;

-- Placement vs backlogs
SELECT
    s.backlogs,
    COUNT(*) AS total_students,
    SUM(
        CASE
            WHEN p.placement_status = 'Placed' THEN 1
            ELSE 0
        END
    ) AS placed_students,
    ROUND(
        SUM(
            CASE
                WHEN p.placement_status = 'Placed' THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS placement_rate
FROM students s
JOIN placements p
    ON s.student_id = p.student_id
GROUP BY s.backlogs
ORDER BY s.backlogs;

-- Placement vs aptitude score
SELECT
    CASE
        WHEN s.aptitude_score < 60 THEN 'Below 60'
        WHEN s.aptitude_score < 75 THEN '60 - 74'
        WHEN s.aptitude_score < 90 THEN '75 - 89'
        ELSE '90+'
    END AS aptitude_range,
    COUNT(*) AS total_students,
    SUM(
        CASE
            WHEN p.placement_status = 'Placed' THEN 1
            ELSE 0
        END
    ) AS placed_students,
    ROUND(
        SUM(
            CASE
                WHEN p.placement_status = 'Placed' THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS placement_rate
FROM students s
JOIN placements p
    ON s.student_id = p.student_id
GROUP BY
    CASE
        WHEN s.aptitude_score < 60 THEN 'Below 60'
        WHEN s.aptitude_score < 75 THEN '60 - 74'
        WHEN s.aptitude_score < 90 THEN '75 - 89'
        ELSE '90+'
    END
ORDER BY aptitude_range;

-- Placement vs communication score
SELECT
    CASE
        WHEN s.communication_score < 60 THEN 'Below 60'
        WHEN s.communication_score < 75 THEN '60 - 74'
        WHEN s.communication_score < 90 THEN '75 - 89'
        ELSE '90+'
    END AS communication_range,
    COUNT(*) AS total_students,
    SUM(
        CASE
            WHEN p.placement_status = 'Placed' THEN 1
            ELSE 0
        END
    ) AS placed_students,
    ROUND(
        SUM(
            CASE
                WHEN p.placement_status = 'Placed' THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS placement_rate
FROM students s
JOIN placements p
    ON s.student_id = p.student_id
GROUP BY
    CASE
        WHEN s.communication_score < 60 THEN 'Below 60'
        WHEN s.communication_score < 75 THEN '60 - 74'
        WHEN s.communication_score < 90 THEN '75 - 89'
        ELSE '90+'
    END
ORDER BY communication_range;

-- Placement vs certifications
SELECT
    s.certification_count,
    COUNT(*) AS total_students,
    SUM(
        CASE
            WHEN p.placement_status = 'Placed' THEN 1
            ELSE 0
        END
    ) AS placed_students,
    ROUND(
        SUM(
            CASE
                WHEN p.placement_status = 'Placed' THEN 1
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS placement_rate
FROM students s
JOIN placements p
    ON s.student_id = p.student_id
GROUP BY s.certification_count
ORDER BY s.certification_count;