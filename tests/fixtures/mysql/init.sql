-- Write acceptance tables, shaped like postgres-large's write_acceptance schema:
-- an identity key and two unique text keys, a narrow integer table, and a table
-- with a trigger. The writer may select, update and insert named columns only.
CREATE DATABASE write_acceptance CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
USE write_acceptance;
CREATE TABLE companies (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    domain VARCHAR(255) NOT NULL UNIQUE,
    name VARCHAR(255) NOT NULL,
    evidence_url VARCHAR(512) NOT NULL UNIQUE,
    notes TEXT NULL
) ENGINE=InnoDB;
CREATE TABLE cells (k INT NOT NULL PRIMARY KEY, v INT NOT NULL) ENGINE=InnoDB;
CREATE TABLE audit (note VARCHAR(32) NOT NULL) ENGINE=InnoDB;
CREATE TABLE audited (id BIGINT NOT NULL PRIMARY KEY, name VARCHAR(64)) ENGINE=InnoDB;
CREATE TRIGGER audited_insert BEFORE INSERT ON audited
    FOR EACH ROW INSERT INTO audit VALUES ('insert');
CREATE TRIGGER audited_update BEFORE UPDATE ON audited
    FOR EACH ROW INSERT INTO audit VALUES ('update');
INSERT INTO audited VALUES (1, 'a'), (2, 'b');
CREATE USER 'daita_writer'@'%' IDENTIFIED BY 'writer_password';
GRANT SELECT, UPDATE ON write_acceptance.companies TO 'daita_writer'@'%';
GRANT INSERT (domain, name, evidence_url, notes)
    ON write_acceptance.companies TO 'daita_writer'@'%';
GRANT SELECT, INSERT, UPDATE ON write_acceptance.cells TO 'daita_writer'@'%';
GRANT SELECT, INSERT, UPDATE ON write_acceptance.audited TO 'daita_writer'@'%';
CREATE USER 'daita_reader'@'%' IDENTIFIED BY 'reader_password';
GRANT SELECT ON write_acceptance.* TO 'daita_reader'@'%';
CREATE TABLE fixture_status (ready INT NOT NULL);
INSERT INTO fixture_status VALUES (1);
