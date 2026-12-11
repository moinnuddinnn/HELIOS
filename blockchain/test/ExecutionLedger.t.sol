// SPDX-License-Identifier: MIT
pragma solidity 0.8.30;
import {ExecutionLedger} from "../src/ExecutionLedger.sol";

contract Outsider {
    function register(ExecutionLedger ledger) external {
        ledger.registerWorker(bytes32(uint256(1)), bytes32(uint256(2)));
    }

    function record(ExecutionLedger ledger) external {
        ledger.recordExecution(
            bytes32(uint256(3)), bytes32(uint256(1)), bytes32(uint256(4)), bytes32(uint256(5)), bytes32(uint256(6))
        );
    }
}

contract ExecutionLedgerTest {
    ExecutionLedger ledger;
    bytes32 constant W = bytes32(uint256(1));
    bytes32 constant K = bytes32(uint256(2));
    bytes32 constant T = bytes32(uint256(3));
    bytes32 constant A = bytes32(uint256(4));
    bytes32 constant S = bytes32(uint256(5));
    bytes32 constant R = bytes32(uint256(6));

    function setUp() public {
        ledger = new ExecutionLedger();
    }

    function record() internal {
        ledger.registerWorker(W, K);
        ledger.recordExecution(T, W, A, S, R);
    }

    function testRecord() public {
        record();
        (bytes32 w, bytes32 a, bytes32 s, bytes32 r) = ledger.completions(T);
        require(w == W && a == A && s == S && r == R, "wrong evidence");
        require(ledger.totalCompleted() == 1 && ledger.contributions(W) == 1, "wrong credit");
    }

    function testUnauthorizedRegistration() public {
        Outsider outsider = new Outsider();
        (bool ok,) = address(outsider).call(abi.encodeCall(Outsider.register, (ledger)));
        require(!ok, "unauthorized registration");
    }

    function testUnauthorizedRecord() public {
        ledger.registerWorker(W, K);
        Outsider outsider = new Outsider();
        (bool ok,) = address(outsider).call(abi.encodeCall(Outsider.record, (ledger)));
        require(!ok, "unauthorized record");
    }

    function testDuplicateTask() public {
        record();
        (bool ok,) =
            address(ledger).call(abi.encodeCall(ExecutionLedger.recordExecution, (T, W, bytes32(uint256(7)), S, R)));
        require(!ok && ledger.totalCompleted() == 1, "duplicate credit");
    }

    function testDuplicateAttempt() public {
        record();
        (bool ok,) =
            address(ledger).call(abi.encodeCall(ExecutionLedger.recordExecution, (bytes32(uint256(7)), W, A, S, R)));
        require(!ok && ledger.totalCompleted() == 1, "duplicate attempt");
    }

    function testUnknownWorker() public {
        (bool ok,) = address(ledger).call(abi.encodeCall(ExecutionLedger.recordExecution, (T, W, A, S, R)));
        require(!ok, "unknown worker accepted");
    }

    function testWorkerKeyCannotChange() public {
        ledger.registerWorker(W, K);
        (bool ok,) = address(ledger).call(abi.encodeCall(ExecutionLedger.registerWorker, (W, R)));
        require(!ok && ledger.workerKeys(W) == K, "key changed");
    }

    function testZeroHash() public {
        ledger.registerWorker(W, K);
        (bool ok,) = address(ledger).call(abi.encodeCall(ExecutionLedger.recordExecution, (T, W, A, S, bytes32(0))));
        require(!ok, "zero report accepted");
    }
}
