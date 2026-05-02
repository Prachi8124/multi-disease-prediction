import os
from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from models import Admin, User, db, Prediction
from sqlalchemy import func, extract, case
from collections import defaultdict
from datetime import datetime
from io import StringIO, BytesIO 
import csv
from flask import Response

# Blueprint configuration
admin_bp = Blueprint(
    'admin_bp',
    __name__,
    url_prefix='/admin',
    template_folder='Admin/templates',  # Admin/templates folder me saare HTML files rakho
    static_folder='Admin/static'
)

# ---------------- Admin Dashboard ----------------
@admin_bp.route('/index')
@login_required
def admin_index():
    return render_template('admin_index.html')

@admin_bp.route('/dashboard')
@login_required
def dashboard():
    # Real data fetch
    total_users = User.query.count()
    total_predictions = Prediction.query.count()
    total_diseases = db.session.query(Prediction.disease).distinct().count()
    
    users_data = User.query.all()

    return render_template(
        'admin_dashboard.html',
        total_users=total_users,
        total_predictions=total_predictions,
        total_diseases=total_diseases,
        users=users_data
    )

# ---------------- Admin Users ----------------
@admin_bp.route('/admin_users')
@login_required
def admin_users():
    users = User.query.all()
    high_risk_users = []

    for user in users:
        last_prediction = (
            Prediction.query
            .filter_by(user_id=user.id)
            .order_by(Prediction.timestamp.desc())
            .first()
        )
        if last_prediction and last_prediction.risk_level and last_prediction.risk_level.lower() == "high":
            high_risk_users.append(user.name)

    return render_template(
        'admin_users.html',
        users=users,
        high_risk_users=high_risk_users
    )

# ---------------- Delete User ----------------
@admin_bp.route('/delete_user/<int:user_id>')
@login_required
def delete_user(user_id):
    user = User.query.get_or_404(user_id)

    # Delete all predictions for this user
    Prediction.query.filter_by(user_id=user.id).delete()

    # Delete the user
    db.session.delete(user)
    db.session.commit()

    flash(f"User {user.name} deleted successfully.", "success")
    return redirect(url_for('admin_bp.admin_users'))

# ---------------- View User ----------------
@admin_bp.route('/view_user/<int:user_id>')
@login_required
def view_user(user_id):
    user = User.query.get_or_404(user_id)
    return render_template('view_user.html', user=user)

# ---------------- Predictions ----------------
@admin_bp.route('/predictions', methods=['GET', 'POST'])
@login_required
def predictions():
    search_query = request.args.get("search", "").strip().lower()

    # Database query with join for username + email
    predictions = (
        db.session.query(Prediction, User)
        .join(User, Prediction.user_id == User.id)
        .all()
    )

    # Search filter
    if search_query:
        predictions = [
            (p, u) for (p, u) in predictions
            if search_query in u.name.lower() or search_query in u.email.lower()
        ]

    return render_template("admin_prediction.html", predictions=predictions)


# --- Export Predictions as CSV ---

@admin_bp.route('/predictions/export')
def export_predictions():
    predictions = (
        db.session.query(Prediction, User)
        .join(User, Prediction.user_id == User.id)
        .all()
    )

    # CSV create
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Username", "Email", "Disease", "Risk Level", "Date"])

    for p, u in predictions:
        writer.writerow([
            p.id,
            u.name,
            u.email,
            p.disease,
            p.risk_level,
            p.timestamp.strftime("%Y-%m-%d %H:%M")
        ])

    # return as CSV response
    response = Response(output.getvalue(), mimetype="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=predictions.csv"
    return response

# ---------------- Admin Login ----------------
@admin_bp.route('/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        admin = Admin.query.filter_by(email=email).first()
        if admin and check_password_hash(admin.password, password):
            login_user(admin)
            flash("Admin logged in successfully!", "success")
            return redirect(url_for('admin_bp.dashboard'))
        else:
            flash("Invalid email or password!", "error")   # yaha bhi flash
    return render_template('admin_login.html')


# ---------------- Admin Logout ----------------
@admin_bp.route('/logout')
@login_required
def admin_logout():
    logout_user()
    flash("Logged out successfully!", "success")
    return redirect(url_for('admin_bp.admin_login'))

# ---------- Admin Forget Password ----------
@admin_bp.route("/forget_password", methods=["GET", "POST"])
def forget_password():
    if request.method == "POST":
        email = request.form.get("email")
        admin = Admin.query.filter_by(email=email).first()

        if not admin:
            flash("Email not found!", "danger")
            return redirect(url_for("admin_bp.forget_password"))

        # Redirect to reset page
        flash("Email verified! Please reset your password.", "success")
        return redirect(url_for("admin_bp.reset_password", admin_id=admin.id))

    return render_template("admin_forget_pass.html")


# ---------- Admin Reset Password ----------
@admin_bp.route("/reset_password/<int:admin_id>", methods=["GET", "POST"])
def reset_password(admin_id):
    admin = Admin.query.get_or_404(admin_id)

    if request.method == "POST":
        new_password = request.form.get("new_password")
        confirm_password = request.form.get("confirm_password")

        if new_password != confirm_password:
            flash("Passwords do not match!", "danger")
            return redirect(url_for("admin_bp.reset_password", admin_id=admin.id))

        admin.password = generate_password_hash(new_password)
        db.session.commit()
        flash("Password reset successfully! Please login again.", "success")
        return redirect(url_for("admin_bp.admin_login"))

    return render_template("admin_reset_pass.html", admin=admin)

# ---------------- Admin Register ----------------
@admin_bp.route('/register', methods=['GET', 'POST'])
def admin_register():
    error = None
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if password != confirm_password:
            error = "Passwords do not match!"
        elif Admin.query.filter_by(email=email).first():
            error = "Email already registered!"
        else:
            hashed_password = generate_password_hash(password)
            admin = Admin(username=name, email=email, password=hashed_password)
            db.session.add(admin)
            db.session.commit()
            flash("Admin registered successfully!", "success")
            return redirect(url_for('admin_bp.admin_login'))

    return render_template('admin_register.html', error=error)

# ========== Settings ==========
import os
import sqlite3
import datetime
from flask import Blueprint, render_template, request, redirect, url_for, flash, send_file
from flask_login import login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from models import db

# Paths
# Paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = r"D:\python code\my Multi disease prediction system\instance\site.db"

# Make sure the instance folder exists
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

BACKUP_FOLDER = os.path.join(BASE_DIR, "..", "backups")
os.makedirs(BACKUP_FOLDER, exist_ok=True)

logs_folder = os.path.join(BASE_DIR, "..", "db")
os.makedirs(logs_folder, exist_ok=True)


# ---------- Settings Page ----------
@admin_bp.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        # --- Update profile ---
        if "update_profile" in request.form:
            current_user.name = request.form.get("name")
            current_user.email = request.form.get("email")
            db.session.commit()
            flash("Profile updated successfully!", "success")
            log_action(current_user.email, "Updated profile")
            return redirect(url_for("admin_bp.settings"))

        # --- Change password ---
        if "change_password" in request.form:
            old_password = request.form.get("old_password")
            new_password = request.form.get("new_password")
            confirm_password = request.form.get("confirm_password")

            if not check_password_hash(current_user.password, old_password):
                flash("Old password is incorrect!", "danger")
            elif new_password != confirm_password:
                flash("New passwords do not match!", "danger")
            else:
                current_user.password = generate_password_hash(new_password)
                db.session.commit()
                flash("Password changed successfully!", "success")
                log_action(current_user.email, "Changed password")
            return redirect(url_for("admin_bp.settings"))

        # --- Data Retention Policy ---
        if "retention_policy" in request.form:
            days = request.form.get("retention_days")
            with open("retention_policy.txt", "w") as f:
                f.write(days)
            flash(f"Data retention policy set to {days}", "success")
            log_action(current_user.email, f"Updated retention policy: {days}")
            return redirect(url_for("admin_bp.settings"))

    # ✅ Fetch logs (for Audit Logs tab)
    logs_db = os.path.join(BASE_DIR, "..", "db", "audit_logs.db")
    conn = sqlite3.connect(logs_db)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT,
            action TEXT,
            timestamp TEXT
        )
    """)
    cur.execute("SELECT * FROM logs ORDER BY id DESC")
    logs = cur.fetchall()
    conn.close()

    return render_template("admin_setting.html", logs=logs)

# -------- Export from Settings (CSV & PDF both) --------
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

@admin_bp.route("/settings/export/<filetype>")
@login_required
def export_predictions_settings(filetype):
    predictions = (
        db.session.query(Prediction, User)
        .join(User, Prediction.user_id == User.id)
        .all()
    )

    if filetype == "csv":
        # --- CSV Export ---
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Username", "Email", "Disease", "Risk Level", "Date"])

        for p, u in predictions:
            writer.writerow([
                p.id,
                u.name,
                u.email,
                p.disease,
                p.risk_level,
                p.timestamp.strftime("%Y-%m-%d %H:%M")
            ])

        response = Response(output.getvalue(), mimetype="text/csv")
        response.headers["Content-Disposition"] = "attachment; filename=predictions.csv"
        return response

    elif filetype == "pdf":
        # --- PDF Export ---
        buffer = BytesIO()   # ✅ Correct for binary
        c = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        # Title
        c.setFont("Helvetica-Bold", 14)
        c.drawString(200, height - 40, "Predictions Report")

        # Table headers
        c.setFont("Helvetica-Bold", 10)
        y = height - 80
        headers = ["ID", "Username", "Email", "Disease", "Risk", "Date"]
        x_positions = [30, 70, 180, 300, 400, 460]
        for i, h in enumerate(headers):
            c.drawString(x_positions[i], y, h)

        # Table rows
        c.setFont("Helvetica", 9)
        y -= 20
        for p, u in predictions:
            if y < 50:
                c.showPage()
                y = height - 50
            row = [
                str(p.id),
                u.name,
                u.email,
                p.disease,
                p.risk_level,
                p.timestamp.strftime("%Y-%m-%d"),
            ]
            for i, val in enumerate(row):
                c.drawString(x_positions[i], y, val)
            y -= 20

        c.save()
        buffer.seek(0)

        return Response(
            buffer,
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment; filename=predictions.pdf"}
        )

    else:
        flash("Invalid export format!", "danger")
        return redirect(url_for("admin_bp.settings"))

# ---------- Clear Predictions ----------
@admin_bp.route("/clear_predictions", methods=["POST"])
@login_required
def clear_predictions():
    option = request.form.get("clear_option")

    try:
        if option == "all":
            # delete all predictions
            Prediction.query.delete()
            db.session.commit()
            flash("All predictions cleared successfully!", "success")
            log_action(current_user.email, "Cleared all predictions")

        elif option == "by_date":
            date_str = request.form.get("date")
            if date_str:
                from datetime import datetime
                selected_date = datetime.strptime(date_str, "%Y-%m-%d").date()
                Prediction.query.filter(Prediction.date == selected_date).delete()
                db.session.commit()
                flash(f"Predictions from {date_str} cleared!", "success")
                log_action(current_user.email, f"Cleared predictions by date {date_str}")

        elif option == "by_user":
            user_id = request.form.get("user_id")
            if user_id:
                Prediction.query.filter_by(user_id=user_id).delete()
                db.session.commit()
                flash(f"Predictions for User ID {user_id} cleared!", "success")
                log_action(current_user.email, f"Cleared predictions for user {user_id}")

        else:
            flash("Invalid option selected!", "danger")

    except Exception as e:
        db.session.rollback()
        flash(f"Error clearing predictions: {str(e)}", "danger")

    return redirect(url_for("admin_bp.settings"))

# ---------- Backup ----------
# ---------- Backup (Safe SQLite Method) ----------
@admin_bp.route("/backup")
@login_required
def backup():
    import sqlite3
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_file = os.path.join(BACKUP_FOLDER, f"backup_{timestamp}.db")
    os.makedirs(BACKUP_FOLDER, exist_ok=True)

    try:
        # Open original DB and backup DB
        conn = sqlite3.connect(DB_PATH)
        bck = sqlite3.connect(backup_file)

        with bck:
            conn.backup(bck)  # Safe backup
        bck.close()
        conn.close()

        flash("Backup created successfully!", "success")
        log_action(current_user.email, "Created DB backup")
        return send_file(backup_file, as_attachment=True)
    except Exception as e:
        flash(f"Backup failed: {str(e)}", "danger")
        return redirect(url_for("admin_bp.settings"))


# ---------- Restore (Safe SQLite Method) ----------
@admin_bp.route("/restore", methods=["POST"])
@login_required
def restore():
    import sqlite3
    if "restore_file" not in request.files:
        flash("No file uploaded", "danger")
        return redirect(url_for("admin_bp.settings"))

    file = request.files["restore_file"]
    if file.filename == "":
        flash("No file selected", "danger")
        return redirect(url_for("admin_bp.settings"))

    restore_path = os.path.join(BACKUP_FOLDER, "restore_temp.db")
    file.save(restore_path)

    try:
        # Backup current DB before overwriting (optional but recommended)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        pre_restore_backup = os.path.join(BACKUP_FOLDER, f"pre_restore_{timestamp}.db")
        conn = sqlite3.connect(DB_PATH)
        bck = sqlite3.connect(pre_restore_backup)
        with bck:
            conn.backup(bck)
        bck.close()
        conn.close()
        log_action(current_user.email, "Pre-restore DB backup created")

        # Restore DB from uploaded file
        conn = sqlite3.connect(DB_PATH)
        restore_conn = sqlite3.connect(restore_path)
        with conn:
            restore_conn.backup(conn)
        restore_conn.close()
        conn.close()

        flash("Database restored successfully!", "success")
        log_action(current_user.email, "Restored DB from backup")
    except Exception as e:
        flash(f"Restore failed: {str(e)}", "danger")

    return redirect(url_for("admin_bp.settings"))


# ---------- Audit Logs Helper ----------
def log_action(user, action):
    logs_db = os.path.join(BASE_DIR, "..", "db", "audit_logs.db")
    conn = sqlite3.connect(logs_db)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT,
            action TEXT,
            timestamp TEXT
        )
    """)
    cur.execute("INSERT INTO logs (user, action, timestamp) VALUES (?, ?, ?)",
                (user, action, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    conn.close()
