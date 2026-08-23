"""
学生成绩管理系统 v1.0
功能：添加学生、查看排名、保存到文件、读取文件
所属章节：00-零基础入门 / 03-Python编程基础
运行环境：Python 3.10+
依赖：无（标准库）

运行：python students.py
"""
import json
import os

DATA_FILE = "students.json"


class StudentManager:
    def __init__(self):
        self.students = {}   # {学号: {name, scores列表}}

    def add_student(self, sid, name, scores):
        self.students[sid] = {"name": name, "scores": scores}
        print(f"已添加：{name}")

    def average(self, sid):
        """计算某学生平均分"""
        if sid not in self.students:
            raise KeyError(f"学号 {sid} 不存在")
        scores = self.students[sid]["scores"]
        return sum(scores) / len(scores)

    def rank(self):
        """按平均分从高到低排名"""
        result = []
        for sid, info in self.students.items():
            result.append((self.average(sid), sid, info["name"]))
        result.sort(reverse=True)
        return result

    def save(self):
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self.students, f, ensure_ascii=False, indent=2)
        print("已保存到", DATA_FILE)

    def load(self):
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                self.students = json.load(f)
            print("已加载", len(self.students), "条记录")


def main():
    manager = StudentManager()
    manager.load()

    while True:
        print("\n=== 学生成绩管理系统 ===")
        print("1. 添加学生  2. 查看排名  3. 保存  4. 退出")
        choice = input("请选择：")

        try:
            if choice == "1":
                sid = input("学号：")
                name = input("姓名：")
                scores_str = input("成绩（逗号分隔）：")
                scores = [float(s) for s in scores_str.split(",")]
                manager.add_student(sid, name, scores)
            elif choice == "2":
                for avg, sid, name in manager.rank():
                    print(f"{name}（{sid}）平均分 {avg:.1f}")
            elif choice == "3":
                manager.save()
            elif choice == "4":
                break
            else:
                print("无效选项")
        except Exception as e:
            print(f"出错了：{e}")


if __name__ == "__main__":
    main()
