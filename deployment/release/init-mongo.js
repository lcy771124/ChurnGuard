const appDB = db.getSiblingDB("churnguard");

appDB.createUser({
    user: process.env.MONGO_USER,
    pwd: process.env.MONGO_PASSWORD,
    roles: [
        {role: "readWrite", db: "churnguard"}
    ]
});

const collections = [
    "predictions",
    "qa_history",
    "agent_history",
    "retention_reports"
];

collections.forEach(function(name) {
    appDB.createCollection(name);
    appDB.getCollection(name).createIndex(
        {created_at: -1}
    );
});

print("CHURNGUARD DATABASE INITIALIZATION COMPLETED");
