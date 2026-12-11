// SPDX-License-Identifier: MIT
pragma solidity 0.8.30;

/// @notice Operator-attested audit ledger, not a proof of physical computation.
contract ExecutionLedger {
    address public immutable operator;
    mapping(bytes32 => bytes32) public workerKeys;
    mapping(bytes32 => uint256) public contributions;
    mapping(bytes32 => bool) public usedAttempts;
    uint256 public totalCompleted;

    struct Completion {
        bytes32 workerId;
        bytes32 attemptId;
        bytes32 specHash;
        bytes32 reportHash;
    }
    mapping(bytes32 => Completion) public completions;

    event WorkerRegistered(bytes32 indexed workerId, bytes32 publicKey);
    event ExecutionRecorded(
        bytes32 indexed taskId,
        bytes32 indexed workerId,
        bytes32 indexed attemptId,
        bytes32 specHash,
        bytes32 reportHash
    );

    constructor() {
        operator = msg.sender;
    }
    modifier onlyOperator() {
        require(msg.sender == operator, "operator only");
        _;
    }

    function registerWorker(bytes32 workerId, bytes32 publicKey) external onlyOperator {
        require(workerId != bytes32(0) && publicKey != bytes32(0), "empty identity");
        require(workerKeys[workerId] == bytes32(0), "worker exists");
        workerKeys[workerId] = publicKey;
        emit WorkerRegistered(workerId, publicKey);
    }

    function recordExecution(bytes32 taskId, bytes32 workerId, bytes32 attemptId, bytes32 specHash, bytes32 reportHash)
        external
        onlyOperator
    {
        require(workerKeys[workerId] != bytes32(0), "unknown worker");
        require(
            taskId != bytes32(0) && attemptId != bytes32(0) && specHash != bytes32(0) && reportHash != bytes32(0),
            "empty commitment"
        );
        require(completions[taskId].reportHash == bytes32(0), "task already recorded");
        require(!usedAttempts[attemptId], "attempt already recorded");
        completions[taskId] = Completion(workerId, attemptId, specHash, reportHash);
        usedAttempts[attemptId] = true;
        contributions[workerId] += 1;
        totalCompleted += 1;
        emit ExecutionRecorded(taskId, workerId, attemptId, specHash, reportHash);
    }
}
